package main

import "math"

// exactExp is e**x computed the same way on every architecture: the method of
// Go's arm64 assembly (math/exp_arm64.s, FDLIBM's exp with fused multiply-adds),
// so it gives arm64's math.Exp bit for bit. math.Exp on amd64 is another
// algorithm (a Taylor series) whose last bits differ for about one input in
// six, which would make scores and probabilities differ between the two
// architectures. The bare-metal images compute the same thing (exp_exact in
// aarch64/baremetal/platform/fmt.s and x86/baremetal/platform/fmt.asm).
func exactExp(x float64) float64 {
	const (
		ln2Hi     = 6.93147180369123816490e-01
		ln2Lo     = 1.90821492927058770002e-10
		log2e     = 1.44269504088896338700e+00
		overflow  = 7.09782712893383973096e+02
		underflow = -7.45133219101941108420e+02
		nearZero  = 1.0 / (1 << 28)
		p1        = 1.66666666666666657415e-01
		p2        = -2.77777777770155933842e-03
		p3        = 6.61375632143793436117e-05
		p4        = -1.65339022054652515390e-06
		p5        = 4.13813679705723846039e-08
	)
	switch {
	case x != x:
		return x
	case x > overflow:
		return math.Inf(1)
	case x < underflow:
		return 0
	case math.Abs(x) < nearZero:
		return 1 + x
	}
	var k float64
	if x < 0 {
		k = math.FMA(log2e, x, -0.5)
	} else {
		k = math.FMA(log2e, x, 0.5)
	}
	ki := int64(k)
	k = float64(ki)
	hi := math.FMA(-ln2Hi, k, x)
	lo := k * ln2Lo
	r := hi - lo
	t := r * r
	c := math.FMA(t, p5, p4)
	c = math.FMA(t, c, p3)
	c = math.FMA(t, c, p2)
	c = math.FMA(t, c, p1)
	c = math.FMA(-t, c, r)
	y := 1 - ((lo - (r*c)/(2-c)) - hi)
	// y * 2**ki, as the assembly scales it
	b := math.Float64bits(y)
	e := int64(b>>52) + ki
	m := 1.0
	if e < 1 {
		e += 52
		m = 1.0 / (1 << 52)
	}
	return math.Float64frombits(b&(1<<52-1)|uint64(e)<<52) * m
}
