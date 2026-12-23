//go:build linux && amd64 && race

package card

// the engine tests hold a whole card in memory, several times as much under
// the race detector
const raced = true
