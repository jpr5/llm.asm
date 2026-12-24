#!/usr/bin/env ruby
# Writes the "Big Picture" pop-up of trustedinference.ai from coverage.yml.
#
#   ruby scripts/site/coverage.rb OUTDIR      # OUTDIR: a checkout of the gh-pages branch
#
# Replaces what is between <!-- big-picture and <!-- /big-picture --> in the
# front page and the developers page. The look and the opening and closing are
# the site's own: assets/big-picture.css and assets/big-picture.js.

require 'yaml'
require 'erb'
require 'cgi'

Encoding.default_external = Encoding::UTF_8
PAGES = %w[index.html developers/index.html].freeze
BLOCK = /<!-- big-picture\b.*?<!-- \/big-picture -->\n/m

# word in coverage.yml => [icon, the word in the cell, the rest of it for screen readers, a note of its own]
STATES = {
  'released' => ['released', 'Released', nil, nil],
  'next' => ['next', 'Next release', nil, nil],
  'fast' => ['fast', 'Fast', 'mode only', nil],
  'fast+progress' => ['fast', 'Fast', 'mode only', 'exact in progress'],
  'progress' => ['progress', 'In progress', nil, nil],
  'none' => [nil, 'Not yet', nil, nil],
  'na' => [nil, "Doesn't apply", nil, nil]
}.freeze

class Coverage
  attr_reader :data

  def initialize(data)
    @data = data
    check
  end

  # Every cell is there, once, and is one of the words above.
  def check
    data['legend'].each_key { |s| STATES.key?(s) or abort "coverage.yml: legend: no such word: #{s}" }
    data['grids'].each do |g|
      g['rows'].each do |r|
        at = "coverage.yml: #{g['id']}, #{r['name']}"
        r['cells'].keys == g['columns'].keys or abort "#{at}: the cells are not the grid's columns, in their order"
        r['cells'].each { |c, s| STATES.key?(s) or abort "#{at}, #{c}: no such word: #{s}" }
        (r['notes'] || {}).each_key { |c| g['columns'].key?(c) or abort "#{at}: a note on no column: #{c}" }
      end
    end
  end

  def h(s)
    CGI.escapeHTML(s.to_s).gsub('&#39;', "'")
  end

  def css(state)
    "bp-is-#{state.split('+').first}"
  end

  def icon(name)
    %(<svg aria-hidden="true" focusable="false"><use href="#bp-#{name}"/></svg>)
  end

  def mark(state)
    return '–' if state == 'none'
    STATES.fetch(state).first ? icon(STATES.fetch(state).first) : ''
  end

  def cell(state, column, note)
    ico, word, rest, own = STATES.fetch(state)
    inner = if ico
              icon(ico) + "<span>#{word}#{%(<span class="sr"> #{rest}</span>) if rest}</span>"
            else
              "#{%(<span aria-hidden="true">–</span>) if state == 'none'}<span class=\"sr\">#{h word}</span>"
            end
    notes = ''
    notes += %(<span class="bp-note bp-note-progress">#{icon('progress')}#{h own}</span>) if own
    notes += %(<span class="bp-note">#{h note}</span>) if note
    %(<td role="cell" class="#{css(state)}"><span class="bp-col" aria-hidden="true">#{h column}</span>) +
      %(<span class="bp-cell"><span class="bp-word">#{inner}</span>#{notes}</span></td>)
  end

  def html
    ERB.new(File.read(File.join(__dir__, 'coverage.html.erb')), trim_mode: '-').result(binding)
  end
end

out = ARGV[0] or abort 'usage: coverage.rb OUTDIR'
html = Coverage.new(YAML.load_file(File.join(__dir__, 'coverage.yml'))).html
PAGES.each do |page|
  path = File.join(out, page)
  text = File.read(path)
  text.scan(BLOCK).size == 1 or abort "#{path}: needs <!-- big-picture --> and <!-- /big-picture --> once"
  File.write(path, text.sub(BLOCK) { html })
  puts page
end
