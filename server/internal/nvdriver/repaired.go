package nvdriver

type release struct {
	version  string
	bulletin int
}

// repaired is the oldest driver of each branch in which NVIDIA has repaired every published hole of the Linux driver,
// and the newest security bulletin that names one for the branch. scripts/ci/known-holes-others.py reads these lines,
// holds them against NVIDIA's own list (github.com/NVIDIA/product-security) for every change and each night, and says
// what to write here.
var repaired = map[int]release{
	535: {"535.309.01", 5821},
	550: {"550.163.01", 5630},
	570: {"570.211.01", 5747},
	575: {"575.51.02", 5630},
	580: {"580.196.11", 5950},
	590: {"590.48.01", 5747},
	595: {"595.112.13", 5950},
	610: {"610.57.04", 5861},
	615: {"615.71.09", 5861},
	620: {"620.73.04", 5950},
}
