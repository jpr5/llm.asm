package imagebuild

import (
	"bufio"
	"cmp"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"hash"
	"hash/crc32"
	"io"
	"os"
	"slices"
	"strings"
	"time"
	"unicode/utf16"
)

// The disk of an image without an operating system: a GPT with one partition, the EFI
// system partition, FAT32, as aarch64/baremetal/mkimage.sh lays it out (its size, its
// clusters, its files). Every number that the disk tools draw at random comes from the
// content here, so the same input gives the same disk.

const (
	sector    = 512
	partFirst = 2048 // the partition's first sector: 1 MiB
	mebi      = 1 << 20
)

// diskFile is a file of the partition: its folder ("" or as LICENSES, EFI/BOOT), its
// name, its length and where its bytes are.
type diskFile struct {
	dir, name string
	size      int64
	open      func() (io.ReadCloser, error)
}

func diskBytes(dir, name string, b []byte) diskFile {
	return diskFile{dir, name, int64(len(b)), func() (io.ReadCloser, error) { return io.NopCloser(strings.NewReader(string(b))), nil }}
}

// wholeFile is a file of this machine that goes onto a disk, in one piece or several.  Its sha256 has been said already, in the manifest and
// in LLM.CFG, by an earlier reading: so the pieces are read in their order, and have to be that file together.
type wholeFile struct {
	path, sum string
	size, at  int64
	h         hash.Hash
}

// piece is a stretch of the file.
func (w *wholeFile) piece(name string, at, size int64) diskFile {
	return diskFile{"", name, size, func() (io.ReadCloser, error) {
		if at == 0 {
			w.at, w.h = 0, sha256.New()
		}
		if at != w.at {
			return nil, fmt.Errorf("%s: its pieces aren't read in their order", w.path)
		}
		f, err := os.Open(w.path)
		if err != nil {
			return nil, err
		}
		return struct {
			io.Reader
			io.Closer
		}{&heldReader{w, io.NewSectionReader(f, at, size)}, f}, nil
	}}
}

type heldReader struct {
	of *wholeFile
	r  io.Reader
}

func (r *heldReader) Read(b []byte) (int, error) {
	n, err := r.r.Read(b)
	r.of.h.Write(b[:n])
	if r.of.at += int64(n); n > 0 && r.of.at == r.of.size && hex.EncodeToString(r.of.h.Sum(nil)) != r.of.sum {
		return n, refuse("%s changed while the image was written", r.of.path)
	}
	return n, err
}

type fatDir struct {
	path    string
	entries []byte
	short   map[string]bool
	first   uint32 // its first cluster
	files   []*fatFile
}

type fatFile struct {
	diskFile
	first uint32
}

type fatDisk struct {
	mib, perCluster int64
	fatGeometry
	id    [16]byte    // what random numbers would be
	names [2][16]byte // the disk's and the partition's GUID, if not from id
	when  time.Time
	dirs  []*fatDir
	next  uint32 // the first free cluster
	table []uint32
}

// fatGeometry is how mkfs.fat divides a partition, to the sector: where a file lies on the disk depends on it, and
// the images that share a model's blocks have to have it in the same place, whoever made them.
type fatGeometry struct {
	track, heads, sectors  int64 // whole tracks: the last sectors can be left over
	reserved, tableSectors int64 // before the first table, and in each of the two
}

func geometry(mib, perCluster int64) fatGeometry {
	g := fatGeometry{track: 63, heads: 255}
	switch {
	case mib <= 128:
		g.track, g.heads = 32, 8
	case mib <= 256:
		g.track, g.heads = 32, 16
	case mib <= 504:
		g.heads = 16
	case mib <= 1008:
		g.heads = 32
	case mib <= 2016:
		g.heads = 64
	case mib <= 4032:
		g.heads = 128
	}
	whole := func(n int64) int64 { return (n + perCluster - 1) / perCluster * perCluster }
	g.sectors = mib * mebi / sector / g.track * g.track
	g.reserved = whole(32)
	n := ((g.sectors-g.reserved)*sector + 16) / (perCluster*sector + 8)
	g.tableSectors = whole(((n+2)*4 + sector - 1) / sector)
	return g
}

// clusters is the number of clusters on the partition.
func (d *fatDisk) clusters() int64 { return (d.sectors - d.reserved - 2*d.tableSectors) / d.perCluster }

// newFatDisk: size as mkimage.sh counts it (bytes: the files but for the licences).
func newFatDisk(bytes int64, id [16]byte, when time.Time) *fatDisk {
	d := &fatDisk{mib: max((bytes+bytes>>6)/mebi+8, 40), perCluster: 1, id: id, when: when.UTC(), next: 2}
	// clusters as large as FAT32 allows (it needs 65,525 of them): the firmware walks a
	// file's cluster chain from its start
	for d.perCluster < 128 && d.mib*1024/d.perCluster >= 70000 {
		d.perCluster *= 2
	}
	d.fatGeometry = geometry(d.mib, d.perCluster)
	d.table = []uint32{0x0ffffff8, 0x0fffffff}
	return d
}

// length is the whole disk's.
func (d *fatDisk) length() int64 { return (d.mib + 2) * mebi }

func (d *fatDisk) clusterBytes() int64 { return d.perCluster * sector }

// take gives n bytes their clusters, one after the other.
func (d *fatDisk) take(n int64) uint32 {
	if n == 0 {
		return 0
	}
	first, count := d.next, uint32((n+d.clusterBytes()-1)/d.clusterBytes())
	for i := range count {
		if i == count-1 {
			d.table = append(d.table, 0x0fffffff)
		} else {
			d.table = append(d.table, first+i+1)
		}
	}
	d.next += count
	return first
}

// shortName is the name as the eleven letters of a directory entry, and whether they are
// all of it; if not, the entry has the long name in front.
func (dir *fatDir) shortName(name string) ([11]byte, bool) {
	var s [11]byte
	copy(s[:], "           ")
	valid := func(p string, n int) bool {
		if p == "" || len(p) > n {
			return false
		}
		for _, r := range p {
			if !strings.ContainsRune("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!#$%&'()-@^_`{}~", r) {
				return false
			}
		}
		return true
	}
	base, ext, dot := strings.Cut(name, ".")
	if valid(base, 8) && (!dot || valid(ext, 3)) {
		copy(s[:], base)
		copy(s[8:], ext)
		dir.short[string(s[:])] = true
		return s, true
	}
	i := strings.LastIndex(name, ".")
	if i < 0 {
		i = len(name)
	}
	letters := func(p string, n int) string {
		p = strings.Map(func(r rune) rune {
			if valid(string(r), 1) {
				return r
			}
			return -1
		}, strings.ToUpper(p))
		return p[:min(len(p), n)]
	}
	b, e := letters(name[:i], 6), letters(name[min(i, len(name)):], 3)
	for n := 1; ; n++ {
		tail := fmt.Sprintf("~%d", n)
		copy(s[:], "           ")
		copy(s[:], b[:min(len(b), 8-len(tail))]+tail)
		copy(s[8:], e)
		if !dir.short[string(s[:])] {
			dir.short[string(s[:])] = true
			return s, false
		}
	}
}

func dosTime(t time.Time) (date, clock uint16) {
	return uint16(max(t.Year()-1980, 0)<<9 | int(t.Month())<<5 | t.Day()), uint16(t.Hour()<<11 | t.Minute()<<5 | t.Second()/2)
}

// entry adds a directory entry, with the long name in front where it needs one.
func (d *fatDisk) entry(dir *fatDir, name string, raw *[11]byte, attr byte, first uint32, size int64) {
	short, whole := [11]byte{}, true
	if raw != nil {
		short = *raw
	} else {
		short, whole = dir.shortName(name)
	}
	if !whole {
		var sum byte
		for _, c := range short {
			sum = sum<<7 | sum>>1
			sum += c
		}
		u := utf16.Encode([]rune(name))
		if len(u)%13 != 0 {
			u = append(u, 0)
		}
		for len(u)%13 != 0 {
			u = append(u, 0xffff)
		}
		for n := len(u) / 13; n > 0; n-- {
			e := make([]byte, 32)
			e[0], e[11], e[13] = byte(n), 0x0f, sum
			if n == len(u)/13 {
				e[0] |= 0x40
			}
			for i, at := range []int{1, 3, 5, 7, 9, 14, 16, 18, 20, 22, 24, 28, 30} {
				binary.LittleEndian.PutUint16(e[at:], u[(n-1)*13+i])
			}
			dir.entries = append(dir.entries, e...)
		}
	}
	e := make([]byte, 32)
	copy(e, short[:])
	e[11] = attr
	date, clock := dosTime(d.when)
	le := binary.LittleEndian
	le.PutUint16(e[14:], clock)
	le.PutUint16(e[16:], date)
	le.PutUint16(e[18:], date)
	le.PutUint16(e[20:], uint16(first>>16))
	le.PutUint16(e[22:], clock)
	le.PutUint16(e[24:], date)
	le.PutUint16(e[26:], uint16(first))
	le.PutUint32(e[28:], uint32(size))
	dir.entries = append(dir.entries, e...)
}

// lay places the files. Folders are at most one within another (EFI/BOOT).
func (d *fatDisk) lay(files []diskFile) error { return d.place(files, false) }

// layInOrder places them one after the other as they come. A model that is first then lies
// where the model alone decides, and the disks of all releases can share its blocks where
// they are stored (scripts/dist/share-aws.py).
func (d *fatDisk) layInOrder(files []diskFile) error { return d.place(files, true) }

// named takes the names that are drawn at random from a sha256 in hex, as mkimage.sh does.
func (d *fatDisk) named(sum string) {
	b, err := hex.DecodeString(sum[56:64])
	if err != nil {
		panic(err)
	}
	copy(d.id[:], []byte{b[3], b[2], b[1], b[0]})
	for i := range d.names {
		h := sum[30*i:]
		h = h[:12] + "4" + h[12:15] + "8" + h[15:30]
		b, err := hex.DecodeString(h)
		if err != nil {
			panic(err)
		}
		slices.Reverse(b[0:4]) // a GUID's first three numbers are little-endian
		slices.Reverse(b[4:6])
		slices.Reverse(b[6:8])
		copy(d.names[i][:], b)
	}
}

func (d *fatDisk) place(files []diskFile, inOrder bool) error {
	byPath := map[string]*fatDir{}
	var folder func(path string) *fatDir
	folder = func(path string) *fatDir {
		if x := byPath[path]; x != nil {
			return x
		}
		if i := strings.LastIndex(path, "/"); i > 0 {
			folder(path[:i])
		} else if path != "" {
			folder("")
		}
		x := &fatDir{path: path, short: map[string]bool{}}
		byPath[path] = x
		d.dirs = append(d.dirs, x)
		return x
	}
	folder("")
	for _, f := range files {
		if f.size >= 1<<32 {
			return fmt.Errorf("%s: FAT32 holds no file of 4 GiB", f.name)
		}
		x := folder(f.dir)
		x.files = append(x.files, &fatFile{diskFile: f})
	}
	place := func(x *fatDir) { // a folder's entries are far fewer than one cluster holds, or a few
		n := int64(32 * 4)
		for _, f := range x.files {
			n += 32 * int64(3+len(f.name)/13)
		}
		x.first = d.take(n)
		x.entries = make([]byte, 0, n)
	}
	if inOrder {
		// what is first keeps its place whatever follows: the root's one cluster, then
		// each file, and a folder right before the first thing in it
		place(byPath[""])
		if d.next != 3 {
			return fmt.Errorf("too many files for the root folder's one cluster of %d bytes", d.clusterBytes())
		}
		done := map[string]int{}
		for _, f := range files {
			for i, c := range f.dir + "/" {
				if x := byPath[f.dir[:i]]; c == '/' && x.first == 0 {
					place(x)
				}
			}
			x := byPath[f.dir]
			x.files[done[f.dir]].first = d.take(f.size)
			done[f.dir]++
		}
	} else {
		for _, x := range d.dirs {
			place(x)
		}
		for _, x := range d.dirs {
			for _, f := range x.files {
				f.first = d.take(f.size)
			}
		}
	}
	if int64(d.next) > d.clusters()+2 {
		return fmt.Errorf("the files take more than the disk's %d MiB", d.mib)
	}
	label := [11]byte{}
	copy(label[:], "LLMASM     ")
	d.entry(byPath[""], "", &label, 0x08, 0, 0)
	for _, x := range d.dirs {
		if x.path == "" {
			continue
		}
		up, name := byPath[""], x.path
		if i := strings.LastIndex(x.path, "/"); i > 0 {
			up, name = byPath[x.path[:i]], x.path[i+1:]
		}
		d.entry(up, name, nil, 0x10, x.first, 0)
		one, two, parent := [11]byte{}, [11]byte{}, up.first
		copy(one[:], ".          ")
		copy(two[:], "..         ")
		if up.path == "" {
			parent = 0 // the root goes by no number
		}
		d.entry(x, "", &one, 0x10, x.first, 0)
		d.entry(x, "", &two, 0x10, parent, 0)
	}
	for _, x := range d.dirs {
		for _, f := range x.files {
			d.entry(x, f.name, nil, 0x20, f.first, f.size)
		}
	}
	return nil
}

func (d *fatDisk) bootSector() []byte {
	b, le := make([]byte, sector), binary.LittleEndian
	copy(b, "\xeb\x58\x90mkfs.fat")
	le.PutUint16(b[11:], sector)
	b[13] = byte(d.perCluster)
	le.PutUint16(b[14:], uint16(d.reserved))
	b[16], b[21] = 2, 0xf8
	le.PutUint16(b[24:], uint16(d.track))
	le.PutUint16(b[26:], uint16(d.heads))
	le.PutUint32(b[28:], partFirst)
	le.PutUint32(b[32:], uint32(d.sectors))
	le.PutUint32(b[36:], uint32(d.tableSectors))
	le.PutUint32(b[44:], d.dirs[0].first)
	le.PutUint16(b[48:], 1) // FSInfo
	le.PutUint16(b[50:], 6) // the copy of this sector
	b[64], b[66] = 0x80, 0x29
	copy(b[67:71], d.id[:4])
	copy(b[71:], "LLMASM     FAT32   ")
	b[90], b[91] = 0xeb, 0xfe // nothing boots from here but UEFI
	b[510], b[511] = 0x55, 0xaa
	return b
}

func (d *fatDisk) infoSector() []byte {
	b, le := make([]byte, sector), binary.LittleEndian
	copy(b, "RRaA")
	copy(b[484:], "rrAa")
	le.PutUint32(b[488:], uint32(d.clusters()+2-int64(d.next)))
	le.PutUint32(b[492:], d.next-1)
	b[510], b[511] = 0x55, 0xaa
	return b
}

// guid is a name made from the content, in the form of a random one.
func (d *fatDisk) guid(n byte) [16]byte {
	if d.names[n] != [16]byte{} {
		return d.names[n]
	}
	g := d.id
	g[0] ^= n
	g[7] = g[7]&0x0f | 0x40
	g[8] = g[8]&0x3f | 0x80
	return g
}

// tables are the disk's first sectors (the protective MBR, the GPT) and its last.
func (d *fatDisk) tables() (first, last []byte) {
	le := binary.LittleEndian
	total := (d.mib + 2) * mebi / sector
	entries := make([]byte, 128*128)
	copy(entries, "\x28\x73\x2a\xc1\x1f\xf8\xd2\x11\xba\x4b\x00\xa0\xc9\x3e\xc9\x3b") // EFI system partition
	part, disk := d.guid(1), d.guid(0)
	copy(entries[16:], part[:])
	le.PutUint64(entries[32:], partFirst)
	le.PutUint64(entries[40:], uint64(partFirst+d.mib*mebi/sector-1))
	for i, c := range utf16.Encode([]rune("EFI system")) {
		le.PutUint16(entries[56+2*i:], c)
	}
	header := func(at, other, table int64) []byte {
		b := make([]byte, sector)
		copy(b, "EFI PART\x00\x00\x01\x00\x5c\x00\x00\x00")
		le.PutUint64(b[24:], uint64(at))
		le.PutUint64(b[32:], uint64(other))
		le.PutUint64(b[40:], 34)
		le.PutUint64(b[48:], uint64(total-34))
		copy(b[56:], disk[:])
		le.PutUint64(b[72:], uint64(table))
		le.PutUint32(b[80:], 128)
		le.PutUint32(b[84:], 128)
		le.PutUint32(b[88:], crc32.ChecksumIEEE(entries))
		le.PutUint32(b[16:], crc32.ChecksumIEEE(b[:92]))
		return b
	}
	mbr := make([]byte, sector)
	copy(mbr[446:], "\x00\x00\x02\x00\xee\xff\xff\xff\x01\x00\x00\x00")
	le.PutUint32(mbr[458:], uint32(min(total-1, 0xffffffff)))
	mbr[510], mbr[511] = 0x55, 0xaa
	first = append(append(mbr, header(1, total-1, 2)...), entries...)
	return first, append(entries[:len(entries):len(entries)], header(total-1, 1, total-33)...)
}

// write writes the whole disk, front to back.
func (d *fatDisk) write(out io.Writer) error { // length() bytes
	w := bufio.NewWriterSize(out, mebi)
	at := int64(0)
	put := func(b []byte) error { n, err := w.Write(b); at += int64(n); return err }
	zeros := make([]byte, mebi)
	fill := func(to int64) error {
		for at < to {
			if err := put(zeros[:min(int64(len(zeros)), to-at)]); err != nil {
				return err
			}
		}
		return nil
	}
	first, last := d.tables()
	const start = partFirst * sector
	table := make([]byte, d.tableSectors*sector)
	for i, c := range d.table {
		binary.LittleEndian.PutUint32(table[4*i:], c)
	}
	end := make([]byte, sector)
	end[510], end[511] = 0x55, 0xaa
	for _, x := range []struct {
		at int64
		b  []byte
	}{{0, first}, {start, d.bootSector()}, {start + sector, d.infoSector()}, {start + 2*sector, end},
		{start + 6*sector, d.bootSector()}, {start + 7*sector, d.infoSector()}, {start + 8*sector, end},
		{start + d.reserved*sector, table}, {start + (d.reserved+d.tableSectors)*sector, table}} {
		if err := fill(x.at); err != nil {
			return err
		}
		if err := put(x.b); err != nil {
			return err
		}
	}
	place := func(c uint32) int64 {
		return start + (d.reserved+2*d.tableSectors+int64(c-2)*d.perCluster)*sector
	}
	var all []*fatFile // folders too, as they lie on the disk
	for _, x := range d.dirs {
		all = append(all, &fatFile{diskBytes("", x.path, x.entries), x.first})
		all = append(all, x.files...)
	}
	slices.SortStableFunc(all, func(x, y *fatFile) int { return cmp.Compare(x.first, y.first) })
	for _, f := range all {
		if f.size == 0 {
			continue
		}
		if err := fill(place(f.first)); err != nil {
			return err
		}
		r, err := f.open()
		if err != nil {
			return err
		}
		n, err := io.Copy(w, io.LimitReader(r, f.size))
		r.Close()
		if at += n; err == nil && n != f.size {
			err = fmt.Errorf("%s changed while the image was written", f.name)
		}
		if err != nil {
			return err
		}
	}
	total := d.length()
	if err := fill(total - int64(len(last))); err != nil {
		return err
	}
	if err := put(last); err != nil {
		return err
	}
	return w.Flush()
}
