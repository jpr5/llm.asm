//go:build noreceipts

package main

// A server without the module of replay receipts (-tags noreceipts; make RECEIPTS=0): a request that asks for one is refused.

import (
	"context"
	"encoding/json"
	"net/http"
)

var errNoPromptIDs = &apiError{http.StatusBadRequest, "invalid_request_error", "receipt_unavailable", "receipt", "this server was built without receipts"}

type receiptFacts struct{}

func newReceiptFacts(Config) *receiptFacts { return nil }

func (*Server) receiptMode() *apiError { return errNoPromptIDs }

type receiptRun struct{}

func (*Server) startReceipt(context.Context, func(), []byte, *parsedChat) (*receiptRun, *apiError) {
	return nil, errNoPromptIDs
}

func (*receiptRun) token(uint32) {}

func (*receiptRun) text(string) {}

func (*receiptRun) sent(uint32) {}

func (*receiptRun) complete(*Done) bool { return true }

func (*receiptRun) finish(int64, string, *stopRun, *toolRun) json.RawMessage { return nil }

func receiptRefused(*receiptRun, error) bool { return false }

type decideReceipt struct{}

func (*Server) startDecideReceipt(context.Context, func(), []byte, string, *picked) (*decideReceipt, *apiError) {
	return nil, errNoPromptIDs
}

func (*decideReceipt) finish(*attDevice, int64, *Done, []map[string]any) json.RawMessage { return nil }
