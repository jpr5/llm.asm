package imagebuild

// What a model may have at most is the engines' to say: these are their numbers once more (TestModelLimits holds them against each engine's).
const (
	layersMost = 255
	rowMost    = 32768   // numbers in a row of a matrix
	vocabMost  = 1 << 20 // tokens: fewer than this
)
