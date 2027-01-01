#!/usr/bin/env ruby
# Renders the per-model pages of trustedinference.ai from scripts/site/families/*.yml.
#
#   ruby scripts/site/models.rb OUTDIR      # OUTDIR: a checkout of the gh-pages branch
#
# Writes OUTDIR/models/index.html, OUTDIR/models/<slug>/index.html and
# OUTDIR/models/build-your-own/index.html (build-your-own.html.erb, .yml).
# One YAML file per model family; release.yml holds the shared settings. No
# page carries a release number, digest, checksum or AMI id, so a release
# needs no edit here.

require 'yaml'
require 'erb'
require 'cgi'
require 'fileutils'

Encoding.default_external = Encoding::UTF_8      # (whatever the shell is set to)

DATA = File.join(__dir__, 'families')
# Sigstore's own cosign image, for checking our images with Docker alone.
COSIGN_IMAGE = 'ghcr.io/sigstore/cosign/cosign:v3.1.7'
# The Helm chart's per-model presets (memory, download), for the Kubernetes recipe.
CHART_VALUES = File.expand_path('../../deploy/helm/tie/values.yaml', __dir__)
CHART_PRESETS = YAML.load_file(CHART_VALUES)['presets']
# The rows of scripts/dist/models.tsv (kind and model of each), and the instance
# type each raw row boots on per cloud and architecture (scripts/dist/raw-sizes.tsv).
DIST = File.expand_path('../dist', __dir__)
ROWS = File.readlines(File.join(DIST, 'models.tsv')).drop(1).map { |l| l.chomp.split("\t") }
  .to_h { |c| [c[0], { 'model' => c[1], 'kind' => c[3] }] }
RAW_SIZES = File.readlines(File.join(DIST, 'raw-sizes.tsv'))
  .reject { |l| l.start_with?('#') || l.start_with?("row\t") || l.strip.empty? }
  .map { |l| l.chomp.split("\t") }
  .to_h { |c| [c[0], { 'aws' => { 'arm64' => c[3], 'amd64' => c[4] }, 'azure' => { 'arm64' => c[5], 'amd64' => c[6] },
                       'gcp' => { 'arm64' => c[7], 'amd64' => c[8] } }] }
# Memory of the instance types the recipes name (GiB): a family's own choice of
# a faster type is kept when it holds what the row needs.
INSTANCE_GIB = { 'c7g.large' => 4, 'c7g.xlarge' => 8, 'm7g.large' => 8, 'c7i.large' => 4, 'c7i.xlarge' => 8,
                 'm7i.large' => 8, 'Standard_D2pls_v5' => 4, 'Standard_D2ps_v5' => 8, 'Standard_D2pls_v7' => 4, 'Standard_D2ps_v7' => 8,
                 'Standard_D2as_v7' => 8,
                 'Standard_D2s_v7' => 8, 'c4a-standard-2' => 8, 'c4a-standard-4' => 16, 'n2-standard-2' => 8 }

out = ARGV[0] or abort 'usage: models.rb OUTDIR'
abort "#{out}: not a directory" unless File.directory?(out)

release = YAML.load_file(File.join(DATA, 'release.yml'))
HOW = YAML.load_file(File.join(DATA, 'how.yml'))
families = Dir[File.join(DATA, '*.yml')].sort
  .reject { |f| %w[release.yml how.yml].include?(File.basename(f)) }
  .map { |f| YAML.load_file(f) }
  .sort_by { |f| [f['order'] || 99, f['slug']] }

# Everything a template can call.
class Page
  attr_reader :f, :r, :families

  def initialize(family, release, families)
    @f = family
    @r = release
    @families = families
  end

  def h(s)
    CGI.escapeHTML(s.to_s)
  end

  def slug(s)
    s.to_s.downcase.gsub(/[^a-z0-9]+/, '-').gsub(/\A-|-\z/, '')
  end

  # Inline markup in the YAML: `code` and [text](url), nothing else.
  def md(s)
    raise "not text, quote it in the YAML (a colon made it a key): #{s.inspect}" if s.is_a?(Hash) || s.is_a?(Array)
    t = h(s)
    t = t.gsub(/`([^`]+)`/) { "<code>#{$1}</code>" }
    t.gsub(/\[([^\]]+)\]\(([^)\s]+)\)/) { %(<a href="#{$2}">#{$1}</a>) }
  end

  def cmd(code, label = nil)
    l = label ? %(<p class="cmd-label">#{md(label)}</p>) : ''
    %(#{l}<div class="cmd multi"><pre class="snippet"><code>#{h(code.to_s.chomp)}</code></pre>) +
      %(<button type="button" class="copy" data-copy>Copy</button><span class="sr-only" role="status" data-copy-status></span></div>)
  end

  def badge(status)
    case status
    when 'tested' then %(<span class="badge ok">verified</span>)
    when 'next' then %(<span class="badge warn">next release</span>)
    when 'untested' then %(<span class="badge warn">needs verification</span>)
    when 'unshipped' then %(<span class="badge off">not shipped</span>)
    else ''
    end
  end

  # A recipe with `arch:` variants carries one badge when they agree, else one per variant.
  ARCH_TAB = { 'arm64' => 'arm64 (Graviton)', 'amd64' => 'x86-64 (Intel)' }.freeze
  def arch_statuses(rc)
    (rc['arch'] || []).map { |a| a['status'] }.uniq
  end

  def recipe_badge(rc)
    return badge(rc['status']) unless rc['arch']
    s = arch_statuses(rc)
    s.size == 1 ? badge(s.first) : ''
  end

  # The command of a recipe, or an arm64 | x86-64 switch over one command per
  # architecture. Without JavaScript every variant shows under its label.
  def recipe_cmd(rc)
    return cmd(rc['code']) unless rc['arch']
    id = h(rc['id'] || slug(rc['title']))
    each = arch_statuses(rc).size > 1
    tabs = rc['arch'].each_with_index.map do |a, i|
      %(<button type="button" role="tab" id="#{id}-#{a['id']}-tab" aria-controls="#{id}-#{a['id']}" aria-selected="#{i.zero?}" tabindex="#{i.zero? ? 0 : -1}" data-arch="#{a['id']}">#{h(a['tab'] || ARCH_TAB.fetch(a['id'], a['id']))}</button>)
    end
    panels = rc['arch'].map do |a|
      label = md(a['label']) + (each ? " #{badge(a['status'])}" : '')
      %(<div class="arch-panel" id="#{id}-#{a['id']}" data-arch="#{a['id']}"><p class="cmd-label">#{label}</p>#{cmd(a['code'])}</div>)
    end
    %(<div class="arch" data-arch-switch><div class="arch-tabs" role="tablist" aria-label="CPU architecture" hidden>#{tabs.join}</div>) +
      panels.join + '</div>'
  end

  # A row of the Variants table: what the reader can do with it, and the recipe if they build it.
  VARIANT = { 'shipped' => ['shipped', 'ok'], 'source' => ['build it yourself', nil], 'next' => ['next release', 'warn'],
              'held' => ['held back', 'off'], 'unshipped' => ['not supported', 'off'] }.freeze
  def variant_status(v)
    label, cls = VARIANT.fetch(v['status']) { abort "#{f['slug']}: variant status #{v['status'].inspect}" }
    ids = ((f['source'] || {})['recipes'] || []).map { |rc| rc['id'] }
    abort "#{f['slug']}: #{v['name']} is build-it-yourself with no recipe" if v['status'] == 'source' && !v['recipe']
    abort "#{f['slug']}: no recipe #{v['recipe']}" if v['recipe'] && !ids.include?(v['recipe'])
    b = %(<span class="badge#{cls ? " #{cls}" : ''}">#{label}</span>)
    v['recipe'] ? %(#{b} <a class="how" href="#build-#{h v['recipe']}">how</a>) : b
  end

  def image(tag)
    img = r['images'][tag] or abort "#{f['slug']}: image #{tag} not in release.yml"
    img.merge('tag' => tag, 'ref' => "#{r['registry']}:#{tag}")
  end

  # A model file that is not baked into an image: the server image runs it from a mounted directory.
  # Returns the docker flags and the line that fetches the file.
  def mount_flags(m)
    flags = "-v $PWD/models:/models:ro -e TIE_MODEL_PATH=/models/#{m['file']} "
    flags += "-e TIE_MODEL_NAME=#{m['model_name']} " if m['model_name']
    fetch = m['url'] ? "mkdir -p models && curl -L -o models/#{m['file']} #{m['url']}\n" : "# models/#{m['file']}: see Build it yourself above\n"
    [flags, fetch]
  end

  # An Azure VM size counts against two vCPU quotas in its region: the regional
  # total (`cores`) and its size family.
  # Standard_E8ps_v7 -> 8 vCPU, StandardEpsv7Family.
  def azure_quota_note(size)
    size =~ /\AStandard_([A-Z])(\d+)([a-z]+)_v7\z/ or abort "#{f['slug']}: no quota family known for #{size}"
    vcpu, fam = $2.to_i, "Standard#{$1}#{$3}v7Family"
    scope = '/subscriptions/$SUB/providers/Microsoft.Compute/locations/westus2'
    base = "#{size} counts against two vCPU quotas in westus2: Total Regional vCPUs (`cores`) and its family, `#{fam}`. Each must have #{vcpu} free; `az vm list-usage --location westus2 -o table` shows yours."
    return "#{base} If one has less, raise it: Portal, Quotas, Compute." if vcpu <= 4
    "#{base} If one has less, raise it to #{vcpu}: in the Portal under Quotas, Compute (region West US 2), or with " \
      "`az quota update --resource-name #{fam} --scope #{scope} --limit-object value=#{vcpu} --resource-type dedicated` " \
      "and the same with `--resource-name cores`, where `SUB=$(az account show --query id -o tsv)` (once per subscription first: `az provider register --namespace Microsoft.Quota`)."
  end

  # The Helm chart in deploy/helm/tie, for the image's row. Its presets give
  # the memory and whether the pod downloads its model.
  def kubernetes_recipe(c, img)
    row = img['tag'].delete_prefix('server-')
    p = CHART_PRESETS[row] or abort "#{f['slug']}: no preset for #{row} in #{CHART_VALUES}"
    kind = p['fetch'] ? 'statefulset' : 'deployment'
    cores = p['cpu'] || 4
    gib = ->(q) { q.to_s.sub(/Gi\z/, ' GiB') }
    {
      'id' => 'kubernetes', 'title' => 'Kubernetes (Helm)', 'status' => c['k8s_status'] || 'untested',
      'text' => "The Helm chart in the repository: a #{p['fetch'] ? 'StatefulSet' : 'Deployment'}, a ClusterIP Service and a generated bearer token, " \
                "on arm64 or x86-64 (AVX2) nodes. #{cores} cores and #{gib.(p['memory'])} per pod. " \
                "The pod runs as a non-root user with a read-only root filesystem.",
      'code' => "git clone --depth 1 https://github.com/jpr5/llm.asm.git\n" \
                "helm install tie llm.asm/deploy/helm/tie --namespace tie --create-namespace \\\n" \
                "  --set model=#{row}\n" \
                "# #{p['fetch'] ? 'the download and ' : ''}the model load\nkubectl -n tie rollout status #{kind}/tie --timeout #{p['fetch'] ? '60m' : '15m'}\n" \
                "TOKEN=$(kubectl -n tie get secret tie -o jsonpath='{.data.api-key}' | base64 -d)\n" \
                'kubectl -n tie port-forward svc/tie 8080:8080 >/dev/null &',
      'gotchas' => [
        "`--set cpu=N` gives each pod N cores, as both request and limit, and the engine runs N threads. Whole cores give the pod the Guaranteed QoS class.",
        (p['fetch'] ? "Each replica downloads the model file into its own #{gib.(p['storage'])} ReadWriteOnce volume before it turns ready, and keeps it across restarts and upgrades. Set `persistence.storageClass` where the cluster has no default." : nil),
        "Plain HTTP inside the cluster. To reach it from outside, `--set ingress.enabled=true` with an ingress controller that terminates TLS.",
        "Pin a release with `--set image.tag=#{img['tag']}-v<release>`. Node selection, the NetworkPolicy, the PodDisruptionBudget and every other value: [docs/kubernetes.md](https://github.com/jpr5/llm.asm/blob/main/docs/kubernetes.md)."
      ].compact + (c['k8s_gotchas'] || []),
      'teardown' => 'helm uninstall tie --namespace tie && kubectl delete namespace tie'
    }
  end

  # A container that is called over the internet has HTTPS with a certificate the reader makes, under the
  # name tie. RSA: the openssl of a Mac writes elliptic-curve keys in a form that the server does not read.
  TLS_MAKE = [
    '# a certificate for the server, under the name "tie", good for 90 days, and its key, for you alone',
    'install -m 600 /dev/null tie.key',
    'openssl req -x509 -newkey rsa:2048 -nodes -days 90 -subj /CN=tie -addext subjectAltName=DNS:tie \\',
    '  -keyout tie.key -out tie.crt'
  ].freeze
  # curl for that server: it takes this certificate and no other, and finds the name tie at $HOST.
  TLS_CURL = '--cacert tie.crt --connect-to tie:8443:$HOST:8443 https://tie:8443'.freeze
  TLS_CALL = "curl -s #{TLS_CURL}/v1/models -H \"Authorization: Bearer $TOKEN\"".freeze
  TLS_NOTE = "The connection is HTTPS. `--cacert tie.crt` accepts your certificate and no other, so nobody on the way can read the token; " \
             "`--connect-to` finds the name `tie` at the machine's address. Another client needs `tie.crt` and the token, never `tie.key`. " \
             "After 90 days the certificate ends: make a new one and start again.".freeze

  # The ways to stand a container image up; the same for every family that ships one.
  def container_recipes(c)
    img = image(c['image'])
    env = c['env'] ? c['env'].map { |k, v| "-e #{k}=#{v} " }.join : ''
    # A named volume, for an image that downloads its model on first start.
    env += "-v #{c['volume']} " if c['volume']
    fetch = ''
    if (m = c['mount'])
      flags, fetch = mount_flags(m)
      env += flags
    end
    out = []
    out << {
      'id' => 'docker', 'title' => 'Docker', 'status' => c['docker_status'] || 'untested',
      'text' => c['docker_text'] || "Any x86-64 (AVX2) or ARM64 host with Docker. The image picks the engine for the CPU. `TIE_API_KEY` is the bearer token.",
      'code' => fetch + "TOKEN=$(openssl rand -hex 24)\n" \
                "docker run -d --name tie -p 127.0.0.1:8080:8080 -e TIE_API_KEY=$TOKEN #{env}#{img['ref']}\n" \
                "# the model loads first\nuntil curl -fs localhost:8080/readyz >/dev/null; do sleep 2; done",
      'gotchas' => [
        "The tag follows the latest release. To pin one, add its number: `#{img['tag']}-v<release>`. `docker buildx imagetools inspect #{img['ref']}` shows the digest.",
        "`--cpus N` limits the engine too: it runs N threads.",
        "It answers on this machine only (`127.0.0.1`), over plain HTTP. For others to reach it, put a TLS-terminating load balancer in front, or give it `TIE_TLS_CERT` and `TIE_TLS_KEY` and publish the port with `-p 8443:8080`: without TLS the token can be read on the way."
      ] + (c['docker_gotchas'] || []),
      'teardown' => 'docker rm -f tie'
    }
    if (y = c['byo'])
      # Another model file of the family, mounted into a server image.
      bimg = image(y['image'] || c['image'])
      flags, bfetch = mount_flags(y)
      out << {
        'id' => 'docker-file', 'title' => 'Docker, your own model file', 'status' => y['status'] || 'untested',
        'text' => y['text'],
        'code' => bfetch + "TOKEN=$(openssl rand -hex 24)\n" \
                  "docker run -d --name tie -p 127.0.0.1:8080:8080 -e TIE_API_KEY=$TOKEN #{flags}#{bimg['ref']}\n" \
                  "until curl -fs localhost:8080/readyz >/dev/null; do sleep 2; done",
        'gotchas' => y['gotchas'] || [],
        'teardown' => 'docker rm -f tie'
      }
    end
    out << kubernetes_recipe(c, img)
    if c['aci']
      out << {
        'id' => 'aci', 'title' => 'Azure Container Instances', 'status' => c['aci_status'] || 'untested',
        'text' => "The quickest way onto Azure. One container, a public IP, billed per second.",
        'code' => "# once per subscription\naz provider register --namespace Microsoft.ContainerInstance --wait\n" \
                  "az group create --name tie-rg --location westus2\n" \
                  "TOKEN=$(openssl rand -hex 24)\n" +
                  TLS_MAKE.join("\n") + "\n" \
                  "az container create --resource-group tie-rg --name tie \\\n" \
                  "  --image #{img['ref']} --os-type Linux \\\n" \
                  "  --cpu #{c['aci']['cpu']} --memory #{c['aci']['memory']} --ports 8443 --ip-address Public \\\n" \
                  "  --secrets crt=\"$(cat tie.crt)\" key=\"$(cat tie.key)\" --secrets-mount-path /tls \\\n" \
                  "  --environment-variables TIE_LISTEN=:8443 TIE_TLS_CERT=/tls/crt TIE_TLS_KEY=/tls/key \\\n" \
                  "  --secure-environment-variables TIE_API_KEY=$TOKEN\n" \
                  "HOST=$(az container show --resource-group tie-rg --name tie --query ipAddress.ip -o tsv)\n" \
                  "rm tie.key\n" \
                  "# the image comes first\nuntil curl -fs #{TLS_CURL}/readyz >/dev/null; do sleep 5; done\n" +
                  TLS_CALL,
        'gotchas' => [
          "ACI runs x86-64 only, at most 4 vCPU per container. #{c['aci']['speed']}",
          TLS_NOTE,
          "The address is open to everyone, and only the token keeps others out. To keep it off the internet, put it in a VNet (`--vnet`, `--subnet`) instead.",
          "If the container doesn't start, `az container logs --resource-group tie-rg --name tie` says why.",
          "The first start pulls the whole image (#{c['image_size']}); allow a few minutes before `/readyz` answers.",
          "A new subscription can run 4 vCPU of containers per region, so one of these at a time."
        ],
        'teardown' => 'az group delete --name tie-rg --yes --no-wait'
      }
    end
    # The same cloud-init for every VM: install Docker, fetch the model file if there is one, start the container.
    cloud_init = [
      'TOKEN=$(openssl rand -hex 24)',
      *TLS_MAKE,
      '# cloud-init.yaml has the token and the key in it, for you alone',
      'install -m 600 /dev/null cloud-init.yaml',
      'cat > cloud-init.yaml <<EOF',
      '#cloud-config',
      'package_update: true',
      'packages: [docker.io]',
      'write_files:',
      "  - {path: /etc/tie/tls.crt, encoding: b64, content: $(base64 < tie.crt | tr -d '\\n')}",
      "  - {path: /etc/tie/tls.key, permissions: '0400', encoding: b64, content: $(base64 < tie.key | tr -d '\\n')}",
      'runcmd:',
      '  - systemctl enable --now docker',
      '  - chown 65532 /etc/tie/tls.key   # the user of the server in the container',
      (c['mount'] && c['mount']['url'] ? "  - mkdir -p /models && curl -L -o /models/#{c['mount']['file']} #{c['mount']['url']}" : nil),
      "  - docker run -d --restart unless-stopped -p 8443:8080 -v /etc/tie:/tls:ro -e TIE_TLS_CERT=/tls/tls.crt -e TIE_TLS_KEY=/tls/tls.key -e TIE_API_KEY=$TOKEN #{env.gsub('$PWD/models', '/models')}#{img['ref']}",
      'EOF'
    ].compact
    ready = "# Docker, the image and the model come first\nuntil curl -fs #{TLS_CURL}/readyz >/dev/null; do sleep 5; done\n" + TLS_CALL
    pull = if c['volume']
      "Docker installs and pulls the image after the machine reports running, then the container downloads its model file into the volume; the `until` line waits for that."
    else
      "Docker installs and pulls the image after the machine reports running#{c['mount'] && c['mount']['url'] ? ', then the model file downloads' : ''}; the `until` line waits for that, usually a few minutes."
    end
    # Boot disk in GB: the clouds' 30 GB unless the family needs room for a downloaded model.
    disk = c['disk_gb'] || 30
    # Notes for every VM recipe, such as how long a first-start download takes.
    vm_notes = c['cloud_gotchas'] || []
    if c['vm']
      out << {
        'id' => 'azure-vm', 'title' => 'Azure ARM VM running the container', 'status' => c['vm_status'] || 'untested',
        'text' => "An Arm64 Ubuntu VM that installs Docker and starts the container at boot (cloud-init). Use this when you want more than 4 vCPU or ARM. It answers with HTTPS on port 8443, which is open to your address only.",
        'code' => (cloud_init + [
          'az group create --name tie-rg --location westus2',
          'az vm create --resource-group tie-rg --name tie \\',
          "  --image Canonical:ubuntu-24_04-lts:server-arm64:latest --size #{c['vm']['size']} --disk-controller-type NVMe \\",
          '  --custom-data cloud-init.yaml --admin-username azureuser --generate-ssh-keys --nsg-rule NONE' + (c['disk_gb'] ? ' \\' : ''),
          (c['disk_gb'] ? "  --os-disk-size-gb #{disk}" : nil),
          '# 8443 from your address only; az vm create named the NSG tieNSG',
          'az network nsg rule create -g tie-rg --nsg-name tieNSG -n open-port-8443 --priority 900 \\',
          '  --protocol Tcp --destination-port-ranges 8443 \\',
          '  --source-address-prefixes $(curl -s https://checkip.amazonaws.com)/32',
          'HOST=$(az vm show -d --resource-group tie-rg --name tie --query publicIps -o tsv)',
          'rm cloud-init.yaml tie.key',
          ready
        ]).compact.join("\n"),
        'gotchas' => [
          "#{c['vm']['size']}: #{c['vm']['desc']}. #{c['vm']['speed']}",
          TLS_NOTE,
          azure_quota_note(c['vm']['size']),
          "`SkuNotAvailable` means the size isn't offered in that region: `az vm list-skus --location westus2 --size #{c['vm']['size']} -o table` lists it where it is, and an empty Restrictions column means your subscription can use it.",
          "Custom data, with the token and the key in it, is readable by anyone with read access to the VM in the subscription. Use a Key Vault secret for anything that matters.",
          "Only your current address can reach 8443, and nothing else is open. Add other clients by listing them all: `az network nsg rule update -g tie-rg --nsg-name tieNSG -n open-port-8443 --source-address-prefixes <cidr> <cidr>`; for anything public, put a load balancer that terminates TLS in front.",
          "`az vm create` asks for an SSH key: `--generate-ssh-keys` takes yours, or writes a pair to `~/.ssh/id_rsa` if you have none. Nothing here uses SSH, and no rule lets it in.",
          "The v7 sizes have NVMe disks only, hence `--disk-controller-type NVMe`.",
          pull
        ] + vm_notes,
        'teardown' => 'az group delete --name tie-rg --yes --no-wait'
      }
    end
    if (e = c['ec2'])
      out << {
        'id' => 'aws-ec2', 'title' => 'AWS EC2 (Graviton) running the container', 'status' => c['ec2_status'] || 'untested',
        'text' => "An arm64 Ubuntu instance that installs Docker and starts the container at boot, from the same cloud-init. It answers with HTTPS on port 8443, which is open to your address only.",
        'code' => (cloud_init + [
          'export AWS_REGION=us-west-2',
          '# the newest Ubuntu 24.04 for arm64, from the account of Canonical',
          'AMI=$(aws ec2 describe-images --owners 099720109477 \\',
          "  --filters 'Name=name,Values=ubuntu/images/hvm-ssd-gp3/ubuntu-noble-24.04-arm64-server-*' \\",
          "  --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)",
          'SG=$(aws ec2 create-security-group --group-name tie-sg --description "TIE 8443" --query GroupId --output text)',
          'aws ec2 authorize-security-group-ingress --group-id $SG --protocol tcp --port 8443 \\',
          '  --cidr $(curl -s https://checkip.amazonaws.com)/32',
          "ID=$(aws ec2 run-instances --image-id $AMI --instance-type #{e['size']} \\",
          '  --security-group-ids $SG --user-data file://cloud-init.yaml \\',
          '  --metadata-options HttpTokens=required \\',
          "  --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=#{disk},VolumeType=gp3}' \\",
          "  --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=tie}]' \\",
          "  --query 'Instances[0].InstanceId' --output text)",
          'aws ec2 wait instance-running --instance-ids $ID',
          "HOST=$(aws ec2 describe-instances --instance-ids $ID \\",
          "  --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)",
          'rm cloud-init.yaml tie.key',
          ready
        ]).join("\n"),
        'gotchas' => [
          "#{e['size']}: #{e['desc']}. #{e['speed']}",
          TLS_NOTE,
          "It uses the region's default VPC. Without one, give `create-security-group` a `--vpc-id` and `run-instances` a `--subnet-id` in a public subnet.",
          "User data, with the token and the key in it, is readable by anyone who can describe the instance's attributes in the account. Use Secrets Manager for anything that matters.",
          "Only your current address can reach 8443. Add other clients with `authorize-security-group-ingress`; for anything public, put a load balancer that terminates TLS in front.",
          pull,
          "No key pair, so no SSH: to change anything, replace the instance. Add `--key-name` and open port 22 if you want a shell."
        ] + vm_notes,
        'teardown' => "aws ec2 terminate-instances --instance-ids $ID\n" \
                      "aws ec2 wait instance-terminated --instance-ids $ID\n" \
                      'aws ec2 delete-security-group --group-id $SG'
      }
    end
    if (g = c['gce'])
      out << {
        'id' => 'gcp-vm', 'title' => 'Google Cloud VM (Axion ARM) running the container', 'status' => c['gce_status'] || 'untested',
        'text' => "An Arm64 Ubuntu VM on Google's Axion (C4A) that installs Docker and starts the container at boot, from the same cloud-init. It answers with HTTPS on port 8443, which is open to your address only.",
        'code' => (cloud_init + [
          'export CLOUDSDK_CORE_PROJECT=your-project',
          'gcloud compute firewall-rules create tie-8443 --allow tcp:8443 --target-tags tie \\',
          '  --source-ranges $(curl -s https://checkip.amazonaws.com)/32',
          "gcloud compute instances create tie --zone us-central1-a --machine-type #{g['size']} \\",
          '  --image-family ubuntu-2404-lts-arm64 --image-project ubuntu-os-cloud \\',
          "  --boot-disk-size #{disk}GB --boot-disk-type hyperdisk-balanced \\",
          '  --tags tie --metadata-from-file user-data=cloud-init.yaml',
          "HOST=$(gcloud compute instances describe tie --zone us-central1-a \\",
          "  --format 'get(networkInterfaces[0].accessConfigs[0].natIP)')",
          'rm cloud-init.yaml tie.key',
          ready
        ]).join("\n"),
        'gotchas' => [
          "#{g['size']}: #{g['desc']}. #{g['speed']}",
          TLS_NOTE,
          "C4A is offered in some zones only: `gcloud compute machine-types list --filter name=#{g['size']}` lists them. Where it isn't, T2A (Ampere Altra) is the older Arm choice: `#{g['t2a'] || g['size'].sub(/\Ac4a-highcpu/, 't2a-standard')}` with `--boot-disk-type pd-balanced`.",
          "A new project has a small vCPU quota per region; `gcloud compute regions describe us-central1` shows it.",
          "Metadata, with the token and the key in it, is readable by anyone with read access to the instance in the project. Use Secret Manager for anything that matters.",
          "The firewall rule lets only your current address reach 8443, on the project's `default` network. Add other ranges with `gcloud compute firewall-rules update tie-8443 --source-ranges`.",
          "An organization policy that forbids external IPs (`constraints/compute.vmExternalIpAccess`) refuses the `create`. Then add `--no-address`, give the network Cloud NAT so the VM can install Docker and fetch the model, add `35.235.240.0/20` to the firewall rule, and reach it through an IAP tunnel: `gcloud compute start-iap-tunnel tie 8443 --local-host-port=localhost:8443 --zone us-central1-a`, with `HOST=localhost`.",
          pull
        ] + vm_notes + (g['notes'] || []),
        'teardown' => "gcloud compute instances delete tie --zone us-central1-a --quiet\n" \
                      'gcloud compute firewall-rules delete tie-8443 --quiet'
      }
    end
    out
  end

  # release.yml `public_amis`: limited for an account held to a few public
  # AMIs per region (only the newest release is public), open with the
  # release account's quota of 500 per region (the ten newest releases
  # public). scripts/site/public-amis.py flips it with the docs.
  def public_amis_limited?
    case r['public_amis']
    when 'limited' then true
    when 'open', nil then false
    else raise "release.yml: public_amis is limited or open, not #{r['public_amis'].inspect}"
    end
  end

  # release.yml `public_cloud_images`: on once the release workflow's azure
  # and gcp jobs have published a release (the community gallery and the
  # Google project exist and hold images); off shows only the recipes that
  # build the image yourself from the raw file.
  def public_cloud_images?
    case r['public_cloud_images']
    when 'on', true then true
    when 'off', false, nil then false
    else raise "release.yml: public_cloud_images is on or off, not #{r['public_cloud_images'].inspect}"
    end
  end

  # The instance type of a raw row on a cloud (raw-sizes.tsv), or the family's
  # own choice (want) where that has at least the memory.
  def raw_size(row, cloud, arch, want = nil)
    s = RAW_SIZES[row] or abort "#{f['slug']}: #{row} has no line in scripts/dist/raw-sizes.tsv"
    need = s[cloud][arch]
    return need unless want
    (INSTANCE_GIB[want] || 0) >= (INSTANCE_GIB[need] || 1 << 20) ? want : need
  end

  # The request that shows a bare-metal image of the row answers, by what its
  # model does (as scripts/dist/smoke.sh asks).
  # The key of the image's HTTPS is in PIN (bm_up).
  def bm_probe(row, host)
    h = "curl -sk --pinnedpubkey \"sha256//$PIN\" https://#{host}:8443"
    auth = '-H "Authorization: Bearer $TOKEN"'
    m = (ROWS[row] or abort "#{f['slug']}: no row #{row} in scripts/dist/models.tsv")['model']
    if m.include?('embedding')
      "#{h}/v1/embeddings #{auth} \\\n  -H 'Content-Type: application/json' -d '{\"input\":[\"Paris is the capital of France.\"]}'"
    elsif m.include?('reranker')
      "#{h}/v1/rerank #{auth} \\\n  -H 'Content-Type: application/json' \\\n" \
        "  -d '{\"query\":\"capital of France\",\"documents\":[\"Berlin is in Germany.\",\"Paris is the capital of France.\"]}'"
    else
      "#{h}/v1/chat/completions #{auth} \\\n  -H 'Content-Type: application/json' -d '{\"messages\":[{\"role\":\"user\",\"content\":\"Say hello.\"}]}'"
    end
  end

  # Waits for a bare-metal image of the row and asks it. It has HTTPS with a key
  # of its own, which the machine's console names (console: the command that prints it).
  def bm_up(row, console)
    "# the model loads first\nuntil curl -fsk -m 5 https://$HOST:8443/healthz >/dev/null; do sleep 5; done\n" \
      "# the key of its HTTPS, from the console, which only your account can read; it can be a few minutes late\n" \
      "until K=$(#{console} | sed -n 's/.*key.s SHA-256: \\([0-9a-f]\\{64\\}\\).*/\\1/p' | tail -1); [ -n \"$K\" ]; do sleep 10; done\n" \
      "PIN=$(printf %s $K | xxd -r -p | base64)\n" + bm_probe(row, '$HOST')
  end

  # "a, b and c"
  def and_list(a)
    a.size < 3 ? a.join(' and ') : "#{a[0..-2].join(', ')} and #{a[-1]}"
  end

  # A note on the family's other bare-metal rows: their names and sizes.
  def bm_others(b, cloud)
    rest = b['rows'].drop(1)
    return [] if rest.empty?
    list = rest.map do |row|
      want = cloud == 'aws' ? [b['instance'], b['instance_x86']] : [nil, nil]
      "#{b['labels'][row]} (`#{row}`: #{raw_size(row, cloud, 'arm64', want[0])} for arm64, #{raw_size(row, cloud, 'amd64', want[1])} for x86-64)"
    end
    route = lambda do |row|
      m = ROWS[row]['model']
      m.include?('embedding') ? '/v1/embeddings' : m.include?('reranker') ? '/v1/rerank' : '/v1/chat/completions'
    end
    first = route.call(b['rows'].first)
    other = rest.reject { |row| route.call(row) == first }.map { |row| "#{b['labels'][row]} answers `#{route.call(row)}`" }
    note = other.empty? ? '' : " #{and_list(other)} instead of `#{first}`: ask that route (`scripts/dist/smoke.sh ROW URL` sends the request it must answer)."
    ["The commands are for #{b['labels'][b['rows'].first]}. The other bare-metal images of this family: #{list.join('; ')}. Put the row in place of `#{b['rows'].first}` (for Google Cloud's image family, with dots and underscores as hyphens) and use its size.#{note}"]
  end

  # Boot our public Azure image version by name (community gallery).
  def azure_public_recipe(row, b)
    gallery = r['azure_gallery'] or abort 'release.yml: public_cloud_images on needs azure_gallery'
    code = lambda do |arch, size, nvme|
      "TOKEN=$(openssl rand -hex 24)\n# ud.txt has the token in it, for you alone\ninstall -m 600 /dev/null ud.txt && echo \"TIE_API_KEY=$TOKEN\" > ud.txt\n" \
      "az group create -n tie -l westus2\n" \
      "az network nsg create -g tie -n tie-nsg\n" \
      "az network nsg rule create -g tie --nsg-name tie-nsg -n http --priority 1000 --protocol Tcp \\\n" \
      "  --destination-port-ranges 8443 --source-address-prefixes \"$(curl -fsS https://checkip.amazonaws.com)/32\"\n" \
      "az vm create -g tie -n tie --size #{size} \\\n" \
      "  --image /CommunityGalleries/#{gallery}/Images/tie-#{row}-#{arch}/Versions/latest \\\n" \
      "  --specialized --security-type Standard --accelerated-networking false#{nvme ? ' --disk-controller-type NVMe' : ''} \\\n" \
      "  --nsg tie-nsg --public-ip-sku Standard --generate-ssh-keys --user-data ud.txt --accept-term && rm ud.txt\n" \
      "HOST=$(az vm show -d -g tie -n tie --query publicIps -o tsv)\n" \
      "az vm boot-diagnostics enable -g tie -n tie\n" +
      bm_up(row, 'az vm boot-diagnostics get-boot-log -g tie -n tie')
    end
    az = { 'arm64' => raw_size(row, 'azure', 'arm64'), 'amd64' => raw_size(row, 'azure', 'amd64') }
    nvme = ->(sz) { sz.end_with?('_v6', '_v7') }
    {
      'id' => 'azure-public', 'title' => 'Azure, public bare-metal image',
      'text' => "Our image, no operating system, in Azure's community gallery `#{gallery}`: one image per model and architecture, `tie-<model>-arm64` or `-amd64`, one version per release (`Versions/latest`, or a release number such as `0.7.0`). The ten newest releases stay. Nothing to build or upload: `az vm create` boots it by name. The token goes in the VM's `userData` as `TIE_API_KEY=...`; launched without one, the image refuses every `/v1/` request.",
      'arch' => [
        { 'id' => 'arm64', 'tab' => 'arm64', 'status' => b.fetch('azure_public_status', r['azure_public_status']) || 'untested',
          'label' => "Arm64, on a #{az['arm64']} (#{az['arm64'].end_with?('_v7') ? 'Cobalt 200' : 'Ampere Altra'}):", 'code' => code.call('arm64', az['arm64'], nvme.(az['arm64'])) },
        { 'id' => 'amd64', 'tab' => 'x86-64', 'status' => b.fetch('azure_public_x86_status', r['azure_public_x86_status']) || 'untested',
          'label' => "x86-64, on a #{az['amd64']} (AMD, NVMe disk):", 'code' => code.call('amd64', az['amd64'], nvme.(az['amd64'])) }
      ],
      'gotchas' => [
        "`--specialized`: the image has no guest agent and nothing to provision. `az vm create` asks for an SSH key anyway and then leaves it out of the VM (`--generate-ssh-keys` uses yours or makes one); there is no SSH and no shell. To change anything, replace the VM.",
        "Secure Boot must be off (`--security-type Standard`): the image is not signed. Accelerated networking must be off: the image drives Azure's synthetic network card.",
        "The v6 and v7 sizes have NVMe disks only and need `--disk-controller-type NVMe`; the v5 sizes take the default (SCSI). The image works with both. Cobalt 100 (`Standard_D2pls_v6`) is not offered to every subscription; where it is, add `--disk-controller-type NVMe`.",
        "`--accept-term` accepts the gallery's legal terms (the repository's licence); without it `az vm create` asks first. A community image is published by us, not Microsoft, and Microsoft gives no support for it. To check what you run, compare the version's `sha256` tag (`az sig image-version show-community`) with the release's `.img.sha256`.",
        "The network security group lets only your current address reach the server. The image has HTTPS of its own, on port 8443. [What its HTTPS holds and what it doesn't](https://github.com/jpr5/llm.asm/blob/main/docs/SECURITY.md#https-in-the-image).",
        "A size counts against the region's vCPU quota and its family's (4 each on a new subscription). The image version is replicated in westus2; other regions: build the image yourself (next)."
      ] + bm_others(b, 'azure'),
      'teardown' => 'az group delete -n tie --yes'
    }
  end

  # Boot our public Compute Engine image by family.
  def gcp_public_recipe(row, b)
    proj = r['gcp_image_project'] or abort 'release.yml: public_cloud_images on needs gcp_image_project'
    fam = lambda { |arch| "tie-#{row}-#{arch}".tr('._', '--') }
    code = lambda do |arch, type, extra|
      "TOKEN=$(openssl rand -hex 24)\n# ud.txt has the token in it, for you alone\ninstall -m 600 /dev/null ud.txt && echo \"TIE_API_KEY=$TOKEN\" > ud.txt\n" \
      "gcloud compute firewall-rules create tie-http --allow tcp:8443 --target-tags tie \\\n" \
      "  --source-ranges \"$(curl -fsS https://checkip.amazonaws.com)/32\"\n" \
      "gcloud compute instances create tie --zone us-central1-a --machine-type #{type} \\\n" \
      "  --image-family #{fam.call(arch)} --image-project #{proj} \\\n" \
      "  #{extra} --no-shielded-secure-boot \\\n" \
      "  --no-service-account --no-scopes --tags tie --metadata-from-file user-data=ud.txt && rm ud.txt\n" \
      "HOST=$(gcloud compute instances describe tie --zone us-central1-a \\\n" \
      "  --format='value(networkInterfaces[0].accessConfigs[0].natIP)')\n" +
      bm_up(row, 'gcloud compute instances get-serial-port-output tie --zone us-central1-a 2>/dev/null')
    end
    gt = { 'arm64' => raw_size(row, 'gcp', 'arm64'), 'amd64' => raw_size(row, 'gcp', 'amd64') }
    {
      'id' => 'gcp-public', 'title' => 'Google Cloud, public bare-metal image',
      'text' => "Our image, no operating system, in the project `#{proj}`, open to every Google Cloud user: one image family per model and architecture (`#{fam.call('arm64')}`, `#{fam.call('amd64')}`), one image per release; the family gives the newest. The ten newest releases stay. Nothing to build or upload. The token goes in the `user-data` metadata key as `TIE_API_KEY=...`; launched without one, the image refuses every `/v1/` request.",
      'arch' => [
        { 'id' => 'arm64', 'tab' => 'arm64', 'status' => b.fetch('gcp_public_status', r['gcp_public_status']) || 'untested',
          'label' => "Arm64, on a #{gt['arm64']} (Axion):", 'code' => code.call('arm64', gt['arm64'], '--boot-disk-size 10GB --boot-disk-type hyperdisk-balanced --network-interface nic-type=GVNIC') },
        { 'id' => 'amd64', 'tab' => 'x86-64', 'status' => b.fetch('gcp_public_x86_status', r['gcp_public_x86_status']) || 'untested',
          'label' => "x86-64, on an #{gt['amd64']} (Intel):", 'code' => code.call('amd64', gt['amd64'], '--boot-disk-type pd-balanced') }
      ],
      'gotchas' => [
        "To pin a release, use `--image` with its name instead of the family: `#{"tie-#{row}-v0.7.0-arm64".tr('._', '--')}` (dots and underscores become hyphens). Each image's description carries the sha256 of the release's raw image.",
        "C4A boots from Hyperdisk, which needs a disk of at least 4 GB; the image is 1 GB, hence `--boot-disk-size 10GB`. Secure Boot must be off: the image is not signed. On x86-64, Qwen3-4B's image has run on N2, C3, C4, N4 and C4D.  On all but N2, add `--network-interface nic-type=GVNIC`.  C4, N4 and C4D boot from Hyperdisk too: put `--boot-disk-size 10GB --boot-disk-type hyperdisk-balanced` in place of `--boot-disk-type pd-balanced`.  Qwen3-4B runs on a c4-standard-2, which has 7 GB of memory.",
        "An organization policy that forbids external IPs (`constraints/compute.vmExternalIpAccess`) refuses the `create`. Then add `no-address` to the network interface (`--network-interface nic-type=GVNIC,no-address`), set the firewall rule's source to `35.235.240.0/20`, and reach it through an IAP tunnel: `gcloud compute start-iap-tunnel tie 8443 --local-host-port=localhost:8443 --zone us-central1-a`, with `HOST=localhost`.",
        "The firewall rule lets only your current address reach the server. The image has HTTPS of its own, on port 8443. [What its HTTPS holds and what it doesn't](https://github.com/jpr5/llm.asm/blob/main/docs/SECURITY.md#https-in-the-image).",
        "Metadata is readable by anyone with read access to the instance. There is no SSH and no shell."
      ] + bm_others(b, 'gcp'),
      'teardown' => "gcloud compute instances delete tie --zone us-central1-a --quiet\n" \
                    'gcloud compute firewall-rules delete tie-http --quiet'
    }
  end

  # Your own AMI from the released raw image, with the import image.
  def aws_import_recipe(row, b, limited)
    img = "#{r['registry']}:import-$V"
    code = lambda do |arch|
      "# the newest release\nV=$(basename \"$(curl -sLo /dev/null -w '%{url_effective}' #{r['release_url']}/latest)\")\n" \
      "AMI=$(docker run --rm -v ~/.aws:/root/.aws:ro -e AWS_PROFILE \\\n" \
      "  #{img} #{row} --region us-west-2#{arch ? " --arch #{arch}" : ''})"
    end
    {
      'id' => 'aws-import', 'title' => 'AWS, your own AMI',
      'text' => (limited ?
        "Our AWS account is new, and AWS lets a new account make only 5 AMIs public per region until it raises the limit. We've asked for more; until then only recent releases are public. For any release in any region, this makes a private AMI in your own account. " :
        "For any release in any region, this makes a private AMI in your own account: for a release older than the ten that stay public, for a region other than us-west-2 without a copy, or to run only an AMI you made from the signed raw image. ") +
        "The import image downloads the bare-metal image from the GitHub release, checks its signature and checksum, uploads it as an EBS snapshot and registers the AMI with the same settings as ours, then prints its id. Launch it with the command above." +
        (limited ? " Once AWS raises our limit, every release will be public again." : ''),
      'arch' => [
        { 'id' => 'arm64', 'status' => b.fetch('import_status', r['import_status']) || 'untested', 'label' => 'arm64 AMI, for Graviton:', 'code' => code.call(nil) },
        { 'id' => 'amd64', 'status' => b.fetch('import_x86_status', r['import_x86_status']) || 'untested', 'label' => 'x86-64 AMI, for Intel and AMD:', 'code' => code.call('amd64') }
      ],
      'gotchas' => [
        "Your AWS credentials need `ebs:StartSnapshot`, `ebs:PutSnapshotBlock`, `ebs:CompleteSnapshot`, `ec2:RegisterImage`, `ec2:DescribeImages`, `ec2:DescribeSnapshots` and `ec2:CreateTags`. No S3 bucket, no import role.",
        "With AWS SSO, run `aws sso login` first: the container reads your login but can't renew it. Keys in the environment work too: `-e AWS_ACCESS_KEY_ID -e AWS_SECRET_ACCESS_KEY -e AWS_SESSION_TOKEN` in place of the `~/.aws` mount.",
        "On an EC2 instance using its role, set the instance's metadata hop limit to 2 (`aws ec2 modify-instance-metadata-options --http-put-response-hop-limit 2`): the container is one network hop further from the instance's credentials than the instance is.",
        "We ran it on Graviton (c7g) and Intel (c7i) instances, with the instance's role and with keys passed in, for Qwen3-0.6B and 1.7B: 30 and 90 seconds there, then each AMI booted and answered, and refused requests without the token. Those were arm64 AMIs. Not tried: `--arch amd64` (an x86-64 AMI), an account that encrypts new disks by default, and `--kms-key-id`.",
        "To check the import image yourself first: `docker run --rm #{COSIGN_IMAGE} verify #{img} --certificate-identity-regexp '^https://github\\.com/jpr5/llm\\.asm/\\.github/workflows/release\\.yml@refs/tags/v' --certificate-oidc-issuer https://token.actions.githubusercontent.com`. It checks the bare-metal image's signature itself either way.",
        "The snapshot is billed to you as EBS snapshot storage. Any other release: put its tag in place of `$V`."
      ],
      'teardown' => "aws ec2 deregister-image --region us-west-2 --image-id $AMI\n" \
                    "# the import printed the snapshot\naws ec2 delete-snapshot --region us-west-2 --snapshot-id snap-XXXXXXXX"
    }
  end

  # The bare-metal image: public AMIs, and the raw image for Azure and Google Cloud.
  def baremetal_recipes(b)
    row = b['rows'].first
    # The newest release's file, found without a release number in the page.
    fetch = lambda do |arch|
      "# the newest release\nV=$(basename \"$(curl -sLo /dev/null -w '%{url_effective}' #{r['release_url']}/latest)\")\n" \
      "F=tie-#{row}-$V-#{arch}.img.gz\n" \
      "curl -fLO #{r['release_url']}/download/$V/$F -fLO #{r['release_url']}/download/$V/$F.sigstore.json\n" \
      "cosign verify-blob $F --bundle $F.sigstore.json \\\n" \
      "  --certificate-identity https://github.com/jpr5/llm.asm/.github/workflows/release.yml@refs/tags/$V \\\n" \
      "  --certificate-oidc-issuer https://token.actions.githubusercontent.com && gunzip $F\n"
    end
    out = []
    limited = public_amis_limited?
    ami_text = if limited
      "Public AMIs, no operating system, for arm64 (Graviton) and x86-64 (Intel), of recent releases, in us-west-2. The image reads its token from `TIE_API_KEY` in the user data; launched without one it refuses every `/v1/` request. Owner account #{r['ami_owner']}, IMDSv2 only. The command looks up the newest one of #{b['labels'][row]} by name, among AMIs owned by our release account only. For another region, copy it into your own account there (`aws ec2 copy-image --source-region us-west-2 --source-image-id $AMI --region REGION --name NAME`); for an older release, make the AMI in your own account (next)."
    else
      "Public AMIs, no operating system, for arm64 (Graviton) and x86-64 (Intel), of the ten newest releases (from v0.6.2 on), in us-west-2. The image reads its token from `TIE_API_KEY` in the user data; launched without one it refuses every `/v1/` request. Owner account #{r['ami_owner']}, IMDSv2 only. The command looks up the newest release of #{b['labels'][row]} by name, among AMIs owned by our release account only, so it keeps working as releases ship. To pin a release, put its tag in place of `v*`. For another region, copy it into your own account there (`aws ec2 copy-image --source-region us-west-2 --source-image-id $AMI --region REGION --name NAME`); for an older release, make the AMI in your own account (next)."
    end
    ami_code = lambda do |arch, instance|
      "AMI=$(aws ec2 describe-images --region us-west-2 --owners #{r['ami_owner']} \\\n" \
      "  --filters 'Name=name,Values=tie-#{row}-v*-#{arch}' \\\n" \
      "  --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)\n" \
      "TOKEN=$(openssl rand -hex 24)\n# ud.txt has the token in it, for you alone\ninstall -m 600 /dev/null ud.txt && echo \"TIE_API_KEY=$TOKEN\" > ud.txt\n" \
      "aws ec2 run-instances --region us-west-2 --image-id $AMI \\\n" \
      "  --instance-type #{instance} --user-data file://ud.txt \\\n" \
      "  --metadata-options HttpTokens=required,HttpEndpoint=enabled \\\n" \
      "  --security-group-ids sg-XXXXXXXX --subnet-id subnet-XXXXXXXX && rm ud.txt"
    end
    arm = raw_size(row, 'aws', 'arm64', b['instance'])
    x86 = raw_size(row, 'aws', 'amd64', b['instance_x86'])
    out << {
      'id' => 'aws-ami', 'title' => 'AWS, bare-metal AMI',
      'text' => ami_text,
      'arch' => [
        { 'id' => 'arm64', 'status' => b['status'] || 'tested', 'label' => "arm64, on a #{arm} (Graviton):", 'code' => ami_code.call('arm64', arm) },
        { 'id' => 'amd64', 'status' => b['x86_status'] || 'untested', 'label' => "x86-64, on a #{x86} (Intel):", 'code' => ami_code.call('amd64', x86) }
      ],
      'gotchas' => (b['status'] == 'untested' ? [] : [
        "The arm64 us-west-2 AMIs passed our boot test launched from a separate account (28 of 28 checks: serving, 401 without the token, answer, power-off)."]) + [
        "Every release boots new AMIs of each architecture before it goes out, of the images that need the most memory, on their own instance types, and waits for their answers. The x86-64 AMI boots in UEFI mode, so it needs a current (Nitro) instance type; built from main, it has booted AMD (c7a.large) too.",
        "The security group must allow TCP 8443 from your clients only. The image has HTTPS with a key that it makes itself: [how a client knows the right one](https://github.com/jpr5/llm.asm/blob/main/docs/build-your-own.md#https-in-a-disk-without-an-operating-system).",
        "User data is not a secret: anyone who can describe the instance can read it.",
        "There is no SSH and no shell. To change anything, replace the instance."
      ] + bm_others(b, 'aws'),
      'teardown' => 'aws ec2 terminate-instances --region us-west-2 --instance-ids i-XXXXXXXX'
    }
    out << aws_import_recipe(row, b, limited)
    azure_code = lambda do |arch, env|
      fetch.call(arch) + \
        "git clone https://github.com/jpr5/llm.asm.git && cd llm.asm/scripts/baremetal/azure\n" \
        "# az account show --query id -o tsv\nexport TIE_SUBSCRIPTION=your-subscription-id\nexport TIE_HTTPS=1\n#{env}" \
        "export TIE_API_KEY=$(openssl rand -hex 24)\n# ud.txt has the token in it, for you alone\ninstall -m 600 /dev/null ud.txt && echo \"TIE_API_KEY=$TIE_API_KEY\" > ud.txt\n" \
        "./0-check.sh && ./1-make-vhd.sh ../../../../${F%.gz}\n" \
        "./2-upload.sh && TIE_USERDATA=$PWD/ud.txt ./3-launch.sh && rm ud.txt\n" \
        "# the model loads first\nuntil curl -fsk -m 5 https://$(cat .state/ip):8443/healthz >/dev/null; do sleep 5; done\n" \
        "# asks for /healthz, /v1/models and a chat\n./5-http-test.sh"
    end
    pub = public_cloud_images?
    # the Azure scripts pick a 4 GiB Arm64 size and an 8 GiB x86-64 one: a row that
    # needs more on Arm64 names its size
    az_arm = raw_size(row, 'azure', 'arm64')
    az_env = INSTANCE_GIB[az_arm].to_i > 4 ? "export TIE_VM_SIZE=#{az_arm}\n" : ''
    out << azure_public_recipe(row, b) if pub
    out << {
      'id' => 'azure-bm', 'title' => pub ? 'Azure, bare-metal image built yourself' : 'Azure, bare-metal image',
      'text' => (pub ? "For another region, an older release, or an image made in your own subscription from the signed raw file: " : "There is no Azure Marketplace image. ") + "The repo's Azure scripts turn the released raw image into a VHD, upload it, and boot a generation-2 VM from it: Arm64, or x86-64 with `ARCH=x64`. The token goes in the VM's `userData` as `TIE_API_KEY=...`.",
      'arch' => [
        { 'id' => 'arm64', 'tab' => 'arm64', 'status' => b['azure_status'] || 'untested',
          'label' => (az_env.empty? ? 'Arm64, on a Standard_D2pls_v7 (Cobalt 200), or v6 or v5 where your subscription has them:' : "Arm64, on a #{az_arm} (Cobalt 200):"), 'code' => azure_code.call('arm64', az_env) },
        { 'id' => 'amd64', 'tab' => 'x86-64', 'status' => b['azure_x86_status'] || 'untested',
          'label' => 'x86-64, on a Standard_D2s_v7 (Intel) or D2as_v7 (AMD):', 'code' => azure_code.call('amd64', "export TIE_ARCH=x64\n") }
      ],
      'gotchas' => [
        "Arm64: we booted the released Qwen3-0.6B file this way on Standard_D2pls_v5 (Ampere Altra, 2 vCPU), before the v5 sizes stopped getting quota; the scripts now try v7 first, the size the released image boots on from the gallery. It served `/healthz` and refused requests without the token. The chat check through `5-http-test.sh` has not run with these exact commands yet.",
        "x86-64: #{b['azure_x86_note'] || "these commands haven't been run on Azure yet."}",
        "Secure Boot must be off (security type Standard): the image is not signed. Accelerated networking is not used.",
        "`TIE_LOCATION` (default westus2), `TIE_RG` and `TIE_VM_SIZE` can be set the same way as `TIE_SUBSCRIPTION`, or in `config.local.sh` next to the scripts. Everything goes into one resource group. A size counts against the region's vCPU quota and its family's (4 each on a new subscription)."
      ],
      'teardown' => "# deletes the resource group\n./6-cleanup.sh"
    }
    gcp_code = lambda do |arch, env, type|
      fetch.call(arch) + \
        "git clone https://github.com/jpr5/llm.asm.git && cd llm.asm/scripts/baremetal/gcp\n" \
        "export TIE_GCP_PROJECT=your-project TIE_HTTPS=1\n#{env}" \
        "export TIE_API_KEY=$(openssl rand -hex 24)\n# ud.txt has the token in it, for you alone\ninstall -m 600 /dev/null ud.txt && echo \"TIE_API_KEY=$TIE_API_KEY\" > ud.txt\n" \
        "./0-check.sh #{type} && ./1-prebuilt.sh ../../../../${F%.gz}\n" \
        "TIE_USERDATA=$PWD/ud.txt ./3-launch.sh #{type} && rm ud.txt\n" \
        "# through an IAP tunnel\n./5-http-test.sh"
    end
    out << gcp_public_recipe(row, b) if pub
    out << {
      'id' => 'gcp-bm', 'title' => pub ? 'Google Cloud, bare-metal image built yourself' : 'Google Cloud, bare-metal image',
      'text' => (pub ? "For an older release, or an image made in your own project from the signed raw file: " : '') + "The repo's Google Cloud scripts pack the raw image for Compute Engine and boot it: Arm64 on an Axion (C4A) instance, or x86-64 with `ARCH=x86_64` on an N2, C3, C4, N4 or C4D instance. The token goes in the `user-data` metadata key as `TIE_API_KEY=...`.",
      'arch' => [
        { 'id' => 'arm64', 'tab' => 'arm64', 'status' => 'untested',
          'label' => 'Arm64, on a c4a-standard-4 (Axion):', 'code' => gcp_code.call('arm64', '', 'c4a-standard-4') },
        { 'id' => 'amd64', 'tab' => 'x86-64', 'status' => b['gcp_x86_status'] || 'untested',
          'label' => 'x86-64, on an n2-standard-2 (Intel):', 'code' => gcp_code.call('amd64', "export TIE_ARCH=x86_64\n", 'n2-standard-2') }
      ],
      'gotchas' => [
        "The Arm64 image has booted on a C4A instance from our own build, with the token read from the metadata in 1 ms. This released file has not been run there.",
        "x86-64: #{b['gcp_x86_note'] || "these commands haven't been run on Google Cloud yet."} Qwen3-4B's image has run on N2, C3, C4, N4 and C4D, and the scripts pick the boot disk each one takes: Hyperdisk on C4, N4 and C4D.  Qwen3-4B runs on a c4-standard-2, which has 7 GB of memory.",
        "`3-launch.sh` gives the instance no external address; the test script reaches it through an IAP tunnel.",
        "Metadata is readable by anyone with read access to the instance."
      ],
      'teardown' => "# deletes the instances, the firewall rule, the image and the bucket\n./6-cleanup.sh"
    }
    out
  end

  # The bare-metal GPU images (models.tsv's gpu-FAMILY forms): the public AMIs,
  # one per GPU family, and the public Compute Engine image for the L4.
  # The larger models on NVIDIA GPUs (gpu_large in a family's file): the container that downloads the model, and
  # for the rows of gpu_proof_rows (release.yml) the image without an operating system, started with `tie start`.
  def gpu_large_recipes(list)
    list.flat_map do |g|
      id = g['model'].tr('.', '-')
      docker = {
        'id' => "docker-gpu-#{id}", 'platform' => 'docker', 'title' => "#{g['label']}: Docker, NVIDIA GPU", 'status' => g['docker_status'] || 'untested',
        'text' => "#{g['label']} in a container, on a Linux host with #{g['cards']}, NVIDIA's driver and its container toolkit. The first start downloads the model, #{g['download']}, into the volume `tie-models` and checks its sha256. `TIE_API_KEY` turns on the bearer token.",
        'code' => "# the newest release\nV=$(basename \"$(curl -sLo /dev/null -w '%{url_effective}' #{r['release_url']}/latest)\")\n" \
                  "TOKEN=$(openssl rand -hex 24)\n" \
                  "docker run -d --name tie --gpus all -p 127.0.0.1:8080:8080 -e TIE_API_KEY=$TOKEN -v tie-models:/models \\\n" \
                  "  #{r['registry']}:gpu-#{g['row']}-$V\n" \
                  "# the download comes first\nuntil curl -fs localhost:8080/readyz >/dev/null; do sleep 5; done",
        'gotchas' => [
          "It starts in fast mode. #{g['exact']}",
          *g['notes'],
          "By itself it answers one request at a time; the rest wait in a queue. `response_format`, `logprobs`, `logit_bias` and `tools` work as on a CPU.",
          "Keep the volume: the next start, and the next release, find the model there.",
          "It answers on this machine only (`127.0.0.1`), over plain HTTP. For others to reach it, put a TLS-terminating load balancer in front, or give it `TIE_TLS_CERT` and `TIE_TLS_KEY` and publish the port with `-p 8443:8080`: without TLS the token can be read on the way."
        ],
        'teardown' => "docker rm -f tie\n# this deletes the downloaded model too\ndocker volume rm tie-models"
      }
      next [docker] unless (r['gpu_proof_rows'] || []).include?(g['row'])
      [docker, {
        'id' => "aws-gpu-#{id}", 'platform' => 'aws', 'title' => "#{g['label']}: AWS, a GPU server that proves what it runs", 'status' => g['proof_status'] || 'untested',
        'text' => "A machine in your own AWS account with #{g['proof_cards']}. It runs TIE and nothing else: no operating system, and nobody can log in. AWS vouches for the image, the model and each answer. You need [the program `tie`](https://github.com/jpr5/llm.asm/blob/main/docs/START.md#get-tie), and AWS's `aws`, signed in.",
        'code' => "tie start aws --gpu #{g['machine']} --model #{g['model']} --name tie-gpu",
        'gotchas' => [
          "It shows what it creates and what an hour costs, and asks before it does. Then it checks the machine, asks it a question and checks the answer, and prints a `curl` command for yours.",
          "The connection is HTTPS. The machine makes its key itself, and `tie` compares it with the proof before it sends the token. [What its HTTPS holds and what it doesn't](https://github.com/jpr5/llm.asm/blob/main/docs/SECURITY.md#https-in-the-image).",
          "It's AWS's word, not a chip maker's, and nobody vouches for the GPU itself. [Step by step, with what the proof leaves open](https://github.com/jpr5/llm.asm/blob/main/docs/ATTESTED-GPU.md).",
          "New AWS accounts have no room for GPU machines: ask for \"Running On-Demand G and VT instances\", 4 vCPUs, in us-west-2. `tie start` looks first and says where to ask."
        ],
        'teardown' => 'tie stop tie-gpu'
      }]
    end
  end

  def gpu_recipes(g)
    row = g['row']
    label = g['label']
    proj = r['gcp_image_project'] or abort 'release.yml: the GPU recipes need gcp_image_project'
    aws = lambda do |family, type|
      "AMI=$(aws ec2 describe-images --region us-west-2 --owners #{r['ami_owner']} \\\n" \
      "  --filters 'Name=name,Values=tie-#{row}-v*-amd64-#{family}' \\\n" \
      "  --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)\n" \
      "TOKEN=$(openssl rand -hex 24)\n# ud.txt has the token in it, for you alone\ninstall -m 600 /dev/null ud.txt && echo \"TIE_API_KEY=$TOKEN\" > ud.txt\n" \
      "ID=$(aws ec2 run-instances --region us-west-2 --image-id $AMI \\\n" \
      "  --instance-type #{type} --user-data file://ud.txt \\\n" \
      "  --metadata-options HttpTokens=required,HttpEndpoint=enabled \\\n" \
      "  --security-group-ids sg-XXXXXXXX --subnet-id subnet-XXXXXXXX \\\n" \
      "  --query 'Instances[0].InstanceId' --output text)\n" \
      "aws ec2 wait instance-running --region us-west-2 --instance-ids $ID\n" \
      "HOST=$(aws ec2 describe-instances --region us-west-2 --instance-ids $ID \\\n" \
      "  --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)\n" +
      bm_up(row, 'aws ec2 get-console-output --region us-west-2 --instance-id $ID --latest --query Output --output text')
    end
    fam = "tie-#{row}-amd64-nvidia-ad10x".tr('._', '--')
    same = [
      "One request at a time; the rest wait in a queue. This image is for chat, with `response_format` from v0.8.9 on. `/v1/decide` and `/v1/embeddings` are for the CPU images.",
      "It starts in fast mode: the same request gives the same answer each time, but a long answer can differ from the CPU images' exact mode. For exact mode, from v0.8.3 on, add a line `TIE_EXACT=1` to `ud.txt`: the answers are then the CPU images', byte for byte.  Add `\"receipt\": true` to a chat request and the answer comes with [a receipt](/developers/#receipts), which replays on a CPU server too.",
      g['exact_note'] || abort("#{row}: the GPU recipes need exact_note"),
      "The image carries NVIDIA's signed GPU firmware, unmodified, under NVIDIA's licence (on the image as `/NVIDIA/LICENSE.txt`). There is no NVIDIA driver and no CUDA.",
      "The image has HTTPS of its own, on port 8443, with a key that it makes at each start. There is no SSH and no shell. [What its HTTPS holds and what it doesn't](https://github.com/jpr5/llm.asm/blob/main/docs/SECURITY.md#https-in-the-image)."
    ]
    [
      {
        'id' => 'docker-gpu', 'title' => 'Docker, NVIDIA GPU', 'status' => g['docker_status'] || 'untested',
        'text' => "#{label} in a container, on a Linux host with an A10G, L4 or L40S, NVIDIA's driver and its container toolkit. `TIE_API_KEY` turns on the bearer token.",
        'code' => "# the newest release\nV=$(basename \"$(curl -sLo /dev/null -w '%{url_effective}' #{r['release_url']}/latest)\")\n" \
                  "TOKEN=$(openssl rand -hex 24)\n" \
                  "docker run -d --name tie --gpus all -p 127.0.0.1:8080:8080 -e TIE_API_KEY=$TOKEN #{r['registry']}:gpu-#{row}-$V\n" \
                  "# the model loads first\nuntil curl -fs localhost:8080/readyz >/dev/null; do sleep 2; done",
        'gotchas' => [
          "It starts in fast mode. Add `-e TIE_EXACT=1` for exact mode: the answers are then the CPU images', byte for byte.  Add `\"receipt\": true` to a chat request and the answer comes with [a receipt](/developers/#receipts), which replays on a CPU server too.",
          "By itself it answers one request at a time; the rest wait in a queue. `response_format`, `logprobs` and `logit_bias` work from v0.8.9 on, `tools` from v0.9.0 on.",
          "It runs as an ordinary user and has no CUDA in it. The host's driver runs the card.",
          *g['container_notes'],
          "It answers on this machine only (`127.0.0.1`), over plain HTTP. For others to reach it, put a TLS-terminating load balancer in front, or give it `TIE_TLS_CERT` and `TIE_TLS_KEY` and publish the port with `-p 8443:8080`: without TLS the token can be read on the way."
        ],
        'teardown' => 'docker rm -f tie'
      },
      {
        'id' => 'aws-gpu', 'title' => 'AWS, NVIDIA GPU',
        'text' => "#{label} on an NVIDIA GPU, as a public AMI with no operating system, in us-west-2. There are three: one for the A10G (g5), one for the L4 and L40S (g6 and g6e), one for the Blackwell cards (g7 and g7e). The command finds the newest release by name, among AMIs owned by our release account only. The token goes in the user data as `TIE_API_KEY`; launched without one, the image refuses every `/v1/` request.",
        'arch' => [
          { 'id' => 'g5', 'tab' => 'g5 (A10G)', 'status' => g['g5_status'] || 'untested', 'label' => 'On a g5.xlarge (A10G, 24 GB):', 'code' => aws.call('nvidia-ga10x', 'g5.xlarge') },
          { 'id' => 'g6', 'tab' => 'g6 (L4)', 'status' => g['g6_status'] || 'untested', 'label' => 'On a g6.xlarge (L4, 24 GB), or g6e.xlarge (L40S, 48 GB):', 'code' => aws.call('nvidia-ad10x', 'g6.xlarge') },
          { 'id' => 'g7', 'tab' => "#{g['g7_type'].split('.')[0]} (Blackwell)", 'status' => g['g7_status'] || 'untested', 'label' => "On a #{g['g7_type']} (#{g['g7_card']})#{g['g7_more']}:", 'code' => aws.call('nvidia-gb20x', g['g7_type']) }
        ],
        'gotchas' => [
          "New AWS accounts start with little or no GPU quota: ask for \"Running On-Demand G and VT instances\" (4 vCPUs for one of these, 8 for a g7 or g7e) in Service Quotas.",
          "GPU instances are often sold out in one zone and free in the next. `InsufficientInstanceCapacity` means try another subnet.",
          "Each release's GPU AMIs answer a chat request on a real instance before they go public. The security group must allow TCP 8443 from your clients only.",
          "For another region, copy the AMI into your own account there: `aws ec2 copy-image --source-region us-west-2 --source-image-id $AMI --region REGION --name NAME`."
        ] + same,
        'teardown' => 'aws ec2 terminate-instances --region us-west-2 --instance-ids $ID'
      },
      {
        'id' => 'gcp-gpu', 'title' => 'Google Cloud, NVIDIA L4', 'status' => g['gcp_status'] || 'untested',
        'text' => "#{label} on an L4, on a G2 machine, as a public image with no operating system in the project `#{proj}`. The family `#{fam}` gives the newest release.",
        'code' => "TOKEN=$(openssl rand -hex 24)\n# ud.txt has the token in it, for you alone\ninstall -m 600 /dev/null ud.txt && echo \"TIE_API_KEY=$TOKEN\" > ud.txt\n" \
          "gcloud compute firewall-rules create tie-8443 --allow tcp:8443 --target-tags tie \\\n" \
          "  --source-ranges \"$(curl -fsS https://checkip.amazonaws.com)/32\"\n" \
          "gcloud compute instances create tie --zone us-central1-a --machine-type g2-standard-4 \\\n" \
          "  --image-family #{fam} --image-project #{proj} \\\n" \
          "  --boot-disk-type pd-balanced --network-interface nic-type=GVNIC \\\n" \
          "  --maintenance-policy TERMINATE --no-shielded-secure-boot \\\n" \
          "  --no-service-account --no-scopes --tags tie --metadata-from-file user-data=ud.txt && rm ud.txt\n" \
          "HOST=$(gcloud compute instances describe tie --zone us-central1-a \\\n" \
          "  --format='value(networkInterfaces[0].accessConfigs[0].natIP)')\n" +
          bm_up(row, 'gcloud compute instances get-serial-port-output tie --zone us-central1-a 2>/dev/null'),
        'gotchas' => [
          "Your project needs GPU quota: `GPUS_ALL_REGIONS` and `NVIDIA_L4_GPUS`, 1 each.",
          "L4 machines are often sold out in a zone. On `ZONE_RESOURCE_POOL_EXHAUSTED`, or \"does not have enough resources available\", try another zone.",
          "We booted this image on a g2-standard-4 with no external address, through an IAP tunnel; it was ready in about 30 seconds. The command here uses an external address instead.",
          "Exact mode is checked on AWS, on the A10G, L4 and L40S, and on Google Cloud, on the L4."
        ] + same,
        'teardown' => "gcloud compute instances delete tie --zone us-central1-a --quiet\n" \
                      'gcloud compute firewall-rules delete tie-8443 --quiet'
      }
    ]
  end

  # "How it works and what's non-obvious": shared notes from how.yml by key, then the family's own.
  def how
    (f['how'] || []).map { |k| HOW[k] or abort "#{f['slug']}: no note #{k} in how.yml" } + (f['how_extra'] || [])
  end


  # Is it fast enough? Writing speed, one request at a time, from measured numbers only.
  # Decision models (Kev) are judged on time per request instead.
  def speed_rank(s)
    return(s['ms'] <= 1000 ? 2 : 0) if s['ms']
    s['tok_s'] >= 20 ? 2 : (s['tok_s'] >= 10 ? 1 : 0)
  end

  def tier(s)
    label, cls = [['batch only', 'off'], ['usable', 'warn'], ['good', 'ok']][speed_rank(s)]
    %(<span class="badge #{cls}">#{label}</span>)
  end

  def speed_value(s)
    s['ms'] ? "#{s['ms'] >= 1000 ? format('%.1f s', s['ms'] / 1000.0) : "#{s['ms']} ms"} per request" : "#{s['tok_s']} tok/s"
  end

  def speed
    f['speed'] || []
  end

  # Models in the sizing table with no measured speed.
  def speed_unmeasured
    (f['sizing'] || []).map { |z| z['model'] }.reject { |m| speed.any? { |s| s['model'] == m } }
  end

  # "c7g.xlarge (…), 4 threads" -> ["c7g.xlarge (…)", "4"]; no thread count -> [where, nil].
  def speed_where(s)
    s['where'] =~ /\A(.*), (\d+) threads\z/ ? [$1, $2] : [s['where'], nil]
  end

  def speed_threads?
    speed.any? { |s| speed_where(s)[1] }
  end

  # The Fast enough? table, one group per model in first-listed order:
  # [model, rows, pick, best]. pick is the smallest measured machine in the
  # "good" tier (first listed on a tie); with none, best is the fastest measured.
  def speed_groups
    speed.map { |s| s['model'] }.uniq.map do |m|
      rows = speed.select { |s| s['model'] == m }
      pick = rows.each_with_index.select { |s, _| speed_rank(s) == 2 }.min_by { |s, i| [s['vcpu'], i] }
      best = pick ? nil : rows.max_by { |s| s['ms'] ? -s['ms'] : s['tok_s'] }
      [m, rows, pick && pick[0], best]
    end
  end

  # Rows of Fast enough? that are neither the pick nor the best measured: folded
  # away behind "Show all" (shown without JavaScript).
  def speed_extra
    speed_groups.sum { |_, rows, pick, best| rows.count { |s| !s.equal?(pick) && !s.equal?(best) } }
  end

  # "Stand it up": one tab per platform, in this order; a recipe goes under
  # its `platform:` if it names one, else by id, else "Your own server".
  PLATFORMS = [%w[docker Docker], %w[k8s Kubernetes], %w[aws AWS], %w[azure Azure], ['gcp', 'Google Cloud'], ['server', 'Your own server']].freeze
  PLATFORM_OF = { 'docker' => 'docker', 'docker-file' => 'docker', 'docker-gpu' => 'docker', 'kubernetes' => 'k8s', 'aws-ec2' => 'aws', 'aws-ami' => 'aws',
                  'aws-import' => 'aws', 'aci' => 'azure', 'azure-vm' => 'azure', 'azure-bm' => 'azure',
                  'azure-public' => 'azure', 'gcp-vm' => 'gcp', 'gcp-bm' => 'gcp', 'gcp-public' => 'gcp',
                  'aws-gpu' => 'aws', 'gcp-gpu' => 'gcp' }.freeze
  def platform_tabs
    groups = recipes.group_by { |rc| rc['platform'] || PLATFORM_OF[rc['id']] || 'server' }
    bad = groups.keys - PLATFORMS.map(&:first)
    abort "#{f['slug']}: unknown platform #{bad.join(', ')}" unless bad.empty?
    PLATFORMS.select { |id, _| groups[id] }.map { |id, label| [id, label, groups[id]] }
  end

  def speed_none_usable?
    !speed.empty? && speed.none? { |s| speed_rank(s) >= 1 }
  end

  # The endpoints of "Call it". A family with `structured:` gets structured
  # output (docs/STRUCTURED.md) after its chat completions: document field
  # extraction with a JSON Schema, and the answer it gave.
  STRUCTURED_SCHEMA = <<~JSON.chomp
    {"type": "object",
     "properties": {
       "invoice_number": {"type": "string"},
       "date": {"type": "string", "format": "date"},
       "total": {"type": "number", "minimum": 0},
       "currency": {"enum": ["USD", "EUR", "GBP"]},
       "paid": {"type": "boolean"}},
     "required": ["invoice_number", "date", "total", "currency", "paid"],
     "additionalProperties": false}
  JSON
  def structured_endpoint(st)
    doc = 'ACME Industrial Supply Co., INVOICE No. INV-20931, Date: 2026-03-14. ' \
          'Bearings 124.00, bolts 55.50, gaskets 82.50; tax 22.93; TOTAL DUE (USD) 284.93. Payment received: no.'
    code = "curl -s http://localhost:8080/v1/chat/completions -H \"Authorization: Bearer $TOKEN\" \\\n" \
           "  -H 'Content-Type: application/json' -d '{\n" \
           "  \"messages\": [{\"role\": \"user\", \"content\": \"Extract the invoice fields.\\n\\n#{doc}\"}],\n" \
           "  \"response_format\": {\"type\": \"json_schema\", \"json_schema\": {\"name\": \"invoice\", \"strict\": true, \"schema\":\n" +
           STRUCTURED_SCHEMA.lines.map { |l| "    #{l}" }.join.chomp + "}}}'"
    e = { 'path' => 'POST /v1/chat/completions, structured', 'status' => st['status'] || 'untested',
          'text' => 'For field extraction: with `response_format` `json_schema` the reply is JSON of the schema, ' \
                    'checked token by token as it is written, so a reply that ends with `finish_reason` `stop` always ' \
                    'parses and matches; `{"type": "json_object"}` asks for any JSON object. The schema subset and its limits: ' \
                    '[STRUCTURED.md](https://github.com/jpr5/llm.asm/blob/main/docs/STRUCTURED.md).',
          'code' => code }
    e.merge!('answer_label' => st['answer_label'], 'answer' => st['answer']) if st['answer']
    e
  end

  def endpoints
    list = f['endpoints'] || []
    return list unless f['structured']
    i = list.index { |e| e['path'] == 'POST /v1/chat/completions' } or abort "#{f['slug']}: structured without chat completions"
    list[0..i] + [structured_endpoint(f['structured'])] + list[(i + 1)..]
  end

  def recipes
    list = []
    list.concat(container_recipes(f['container'])) if f['container']
    list.concat(f['recipes']) if f['recipes']
    list.concat(baremetal_recipes(f['baremetal'])) if f['baremetal']
    list.concat(gpu_recipes(f['gpu'])) if f['gpu']
    list.concat(gpu_large_recipes(f['gpu_large'])) if f['gpu_large']
    list
  end
end

def render(tpl, page)
  ERB.new(File.read(File.join(__dir__, tpl)), nil, '-').result(page.instance_eval { binding })
end

# The "On this page" sidebar: every h2 and h3 that has an id, in page order, but
# those marked notoc (the recipes under "Stand it up"), placed after the lede
# (a sticky column on wide screens, a floating "Contents" button on narrow ones).
def add_toc(html, slug)
  items = html.scan(%r{<h([23]) id="([^"]+)"([^>]*)>(.*?)</h\1>}m).map do |lvl, id, attrs, inner|
    t = inner.gsub(%r{<span class="badge[^"]*">.*?</span>}m, '').gsub(/<[^>]+>/, '')
    [lvl, id, CGI.unescapeHTML(t).strip.squeeze(' '), attrs.include?('notoc')]
  end
  dup = items.map { |i| i[1] }.group_by(&:itself).select { |_, v| v.size > 1 }.keys
  abort "#{slug}: duplicate heading ids #{dup.join(', ')}" unless dup.empty?
  items = items.reject { |i| i[3] }.map { |i| i[0, 3] }
  return html if items.size < 2
  lis = items.map { |l, id, t| %(      <li class="l#{l}"><a href="##{id}">#{CGI.escapeHTML(t)}</a></li>\n) }.join
  toc = %(  <details class="toc" open>\n    <summary><span class="toc-label">On this page</span><span class="toc-btn">Contents</span></summary>\n    <nav aria-label="On this page"><ul>\n#{lis}    </ul></nav>\n  </details>\n)
  html.sub('<main id="main" class="wrap article v">', '<main id="main" class="wrap article v has-toc">')
      .sub(%r{(<p class="lede">.*?</p>\n)}m) { "#{$1}\n#{toc}" }
end

families.each do |fam|
  page = Page.new(fam, release, families)
  dir = File.join(out, 'models', fam['slug'])
  FileUtils.mkdir_p(dir)
  File.write(File.join(dir, 'index.html'), add_toc(render('model.html.erb', page), fam['slug']))
  puts "models/#{fam['slug']}/index.html"
end
FileUtils.mkdir_p(File.join(out, 'models'))
File.write(File.join(out, 'models', 'index.html'), render('index.html.erb', Page.new({}, release, families)))
puts 'models/index.html'

# "Bring your own model" (models/build-your-own/): the steps of tie build.
# The architectures it takes and the fidelity bounds are read from its rules.go
# and scripts/tie_fidelity.py, so the page cannot list others; the words and
# what we ran are in build-your-own.yml.
BYO_SLUG = 'build-your-own'
BYO_LLAMA_CPP = 'b12855'

class ByoPage < Page
  TIE = File.expand_path('../../server/internal/imagebuild/rules.go', __dir__)
  FIDELITY = File.expand_path('../tie_fidelity.py', __dir__)

  def byo
    @byo ||= YAML.load_file(File.join(__dir__, 'build-your-own.yml'))
  end

  def byo_archs
    src = File.read(TIE)[/^var archBuild = map\[string\]string\{(.*?)\}/m, 1] or abort "#{TIE}: no archBuild"
    ids = src.scan(/"([a-z0-9_-]+)":/).flatten.uniq
    known = byo['archs'].map { |a| a['id'] }
    abort "build-your-own.yml: archs #{(ids - known).join(', ')} missing, #{(known - ids).join(', ')} not in tie" unless ids.sort == known.sort
    byo['archs']
  end

  # [types shown, key in THRESHOLDS]; the types of a row share one bound.
  BOUND_ROWS = [[%w[Q8_0 F16 BF16], 'q8_0'], [%w[Q6_K], 'q6_k'], [%w[Q5_K_M], 'q5_k_m'], [%w[Q4_K_M], 'q4_k_m']].freeze
  def byo_bounds
    src = File.read(FIDELITY)[/^THRESHOLDS = \{(.*?)\}/m, 1] or abort "#{FIDELITY}: no THRESHOLDS"
    t = src.scan(/"(\w+)": \(([\d.]+), ([\d.]+)\)/).map { |k, kl, top| [k, [kl, top]] }.to_h
    BOUND_ROWS.map do |types, key|
      types.each { |ty| abort "#{FIDELITY}: #{ty} has another bound than #{key}" unless t[ty.downcase] == t[key] }
      kl, top = t.fetch(key)
      { 'types' => types.join(', '), 'top1' => top, 'kl' => kl }
    end
  end
end

dir = File.join(out, 'models', BYO_SLUG)
FileUtils.mkdir_p(dir)
File.write(File.join(dir, 'index.html'), add_toc(render('build-your-own.html.erb', ByoPage.new({}, release, families)), BYO_SLUG))
puts "models/#{BYO_SLUG}/index.html"
