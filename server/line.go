package main

// The line of requests that wait for the engine: its numbers, all of them here.

const (
	// queueWaiting requests wait by default. A longer line is kinder than an error; each waiting
	// request keeps its prompt, up to about three times MAX_BODY_BYTES (TestQueueMemoryBounded).
	queueWaiting = 32
	// queueWaitingSmall of them in a container with less memory than smallContainer.
	queueWaitingSmall = 8
	smallContainer    = 2 << 30
	// pendingBodies are read and parsed at once beside what the engines run; the next ones wait for a place.
	pendingBodies = 4
)

// defaultQueue is the line's length when none is asked for; files: the cgroup's memory limit.
func defaultQueue(files []string) int {
	if c := cgroupMemLimit(files); c > 0 && c < smallContainer {
		return queueWaitingSmall
	}
	return queueWaiting
}
