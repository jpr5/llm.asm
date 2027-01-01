package main

// The line of requests that wait for the engine: its numbers, all of them here.

import "time"

const (
	// queueWaiting requests wait by default. A longer line is kinder than an error; each waiting
	// request keeps its prompt, up to about three times TIE_MAX_BODY_BYTES (TestQueueMemoryBounded).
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
	// waitMost is how long a request waits in line, and workMost how long it may take from then on,
	// where the operator hasn't set TIE_REQUEST_TIMEOUT, which counts both together.
	waitMost = 5 * time.Minute
	workMost = 30 * time.Minute
	// yieldAfter: while one client's requests are all that run, a request of another one that waits
	// gets the slot of the one that has worked longest, once that has had this long.
	yieldAfter = 5 * time.Minute
	// retryMost is the longest Retry-After: whoever comes back sooner than its turn waits in line.
	retryMost = 60 * time.Second
	// Somebody who would wait longer than tooLong times the limit is told at once, once timedLeast
	// answers have been timed.
	tooLong    = 1.5
	timedLeast = 3
)

// defaultQueue is the line's length when none is asked for; files: the cgroup's memory limit.
func defaultQueue(files []string) int {
	if c := cgroupMemLimit(files); c > 0 && c < smallContainer {
		return queueWaitingSmall
	}
	return queueWaiting
}
