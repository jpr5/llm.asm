package main

// The line of requests that wait for the engine: its numbers, all of them here.

import "time"

const (
	// queueWaiting requests wait by default. A longer line is kinder than an error; each waiting
	// request keeps its prompt, up to about three times MAX_BODY_BYTES (TestQueueMemoryBounded).
	queueWaiting = 32
	// queueWaitingSmall of them in a container with less memory than smallContainer.
	queueWaitingSmall = 8
	smallContainer    = 2 << 30
	// pendingBodies are read and parsed at once beside what the engines run; the next ones wait for a place.
	pendingBodies = 4
	// signAfter is when a stream that still waits gets its head and a comment, signEvery when the
	// next comments follow: proxies and clients give up a connection that says nothing for a minute.
	signAfter = 10 * time.Second
	signEvery = 15 * time.Second
	// signWrite: a client that doesn't take a comment within this time has gone.
	signWrite = 2 * time.Second
)

// defaultQueue is the line's length when none is asked for; files: the cgroup's memory limit.
func defaultQueue(files []string) int {
	if c := cgroupMemLimit(files); c > 0 && c < smallContainer {
		return queueWaitingSmall
	}
	return queueWaiting
}
