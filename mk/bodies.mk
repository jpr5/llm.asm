# What a request makes the server hold before it has its turn, for every body that can be made of every field of every route
# (server/bodies_test.go).  `go test` takes one body in 1009; this all 1.6 million, or BODIES=I/N of them (I from 0 to N-1); -1 to -4: a quarter each
.PHONY: test-bodies test-bodies-1 test-bodies-2 test-bodies-3 test-bodies-4
test-bodies-1 test-bodies-2 test-bodies-3 test-bodies-4: test-bodies-%:
	$(MAKE) test-bodies BODIES=$$(($* - 1))/4
BODIES ?= 0/1
BODIES_JOBS ?= $(shell getconf _NPROCESSORS_ONLN)
test-bodies:
	@mkdir -p $(BUILD)/bodies
	cd server && $(GO) test -c -o $(abspath $(BUILD))/bodies/bodies.test .
	@rm -f $(BUILD)/bodies/*.txt; \
	i=$(firstword $(subst /, ,$(BODIES))); n=$(lastword $(subst /, ,$(BODIES))); k=0; while [ $$k -lt $(BODIES_JOBS) ]; do \
	  (cd server && BODIES_PART=$$((i + n * k))/$$((n * $(BODIES_JOBS))) GOMAXPROCS=2 $(abspath $(BUILD))/bodies/bodies.test -test.run '^TestBodiesAreBounded$$' -test.v \
	    -test.timeout 80m > $(abspath $(BUILD))/bodies/$$k.txt 2>&1) & k=$$((k + 1)); done; wait; \
	grep -h -E 'MiB to read|KiB kept|of a processor|^panic|FATAL' $(BUILD)/bodies/*.txt | head -50; grep -h 'bodies of' $(BUILD)/bodies/*.txt | awk '{n += $$2} END {print n + 0, "bodies"}'; \
	test $$(grep -l '^--- PASS: TestBodiesAreBounded' $(BUILD)/bodies/*.txt | wc -l) -eq $(BODIES_JOBS)
