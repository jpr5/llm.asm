#!/usr/bin/env python3
"""Where the cases come from: python3 make_cases.py checks that every note in cases.jsonl is one that this file makes.

Everything is invented and put together at random, from a fixed seed.  The numbers are drawn from around the usual limits, so the cases are close calls
on purpose.  No name, sex, age, origin or religion is in them.  `loans` is every one of the first 1,000.  `er` and `plane` are picked: see README.md."""
import json, os, random

PURPOSE = ["Debt consolidation", "Home repair", "Used car", "Medical bills", "Moving costs", "Wedding", "Small business equipment", "Roof replacement", "Dental work", "Tuition"]
JOB = ["Warehouse supervisor", "Nurse", "Electrician", "Restaurant manager", "Delivery driver", "Bookkeeper", "Teacher", "Machinist", "Sales representative", "Self-employed contractor"]
COMPLAINT = ["Chest tightness", "Headache", "Dizziness", "Stomach pain", "Palpitations", "Cough", "Back pain", "Shortness of breath on stairs", "Fall with a bump on the head", "Calf pain", "Vomiting", "Tingling in one hand"]
FINDING = [("Tire wear, left main wheel", "wear at %d%% of the limit"), ("Oil use, engine 2", "%d%% of the allowed rate, last flight"), ("Brake wear pin, right main wheel", "%d%% of the wear limit"),
    ("Hydraulic seep at the right landing gear", "%d%% of the allowed drip rate"), ("Dent in the left wing leading edge", "depth %d%% of the limit"), ("Fan blade nick, engine 1", "%d%% of the blend limit"),
    ("Vibration, engine 2", "%d%% of the limit in cruise"), ("Fuel stain under the right wing", "area %d%% of the limit"), ("Cabin pressure leak rate", "%d%% of the limit")]

STAFF = ["Sales manager", "Finance director", "Project manager", "Purchasing manager", "Plant manager", "Customer service manager"]
LAWYER = ["In-house lawyer", "In-house lawyer", "Outside lawyer"]
SUBJECT = ["Late deliveries", "Price change for a customer", "End of a supplier contract", "Delay in a building project", "Warranty claim", "Refund for a customer", "Payment terms", "Faulty parts", "Letter to a supplier", "Notes from Monday's meeting"]

def loan(r, i):
    c = r.choice
    income = r.randrange(2800, 7600, 50); share = r.uniform(.28, .50); debt = int(income * share / 10) * 10
    late = c([0, 0, 1, 1, 2, 3]); years = c([1, 1, 2, 3, 4, 5, 7]); amount = r.randrange(4000, 26000, 500); term = c([24, 36, 48, 60])
    return "\n".join(["Loan application #%d" % i, "", "Amount requested: $%s" % format(amount, ","), "Term: %d months" % term, "Purpose: %s" % c(PURPOSE),
        "Occupation: %s, %d year%s in current job" % (c(JOB), years, "" if years == 1 else "s"), "Monthly income before tax: $%s" % format(income, ","),
        "Monthly debt payments, rent included: $%s" % format(debt, ","), "Credit score: %d" % r.randrange(600, 721), "Late payments in the last 24 months: %d" % late,
        "Savings: $%s" % format(r.randrange(300, 12000, 100), ",")])

def er(r, i):
    c = r.choice; s = r.randrange(108, 152)
    return "\n".join(["Triage note #%d" % i, "", "Adult, walked in alone.", "Complaint: %s, for %s" % (c(COMPLAINT), c(["1 hour", "3 hours", "6 hours", "1 day", "2 days", "4 days"])),
        "Pain: %d of 10" % r.randrange(0, 5), "Course: %s" % c(["getting better", "getting better", "unchanged", "comes and goes", "gone on arrival"]),
        "Blood pressure: %d/%d" % (s, int(s * r.uniform(.58, .64))), "Heart rate: %d" % r.randrange(60, 102), "Breathing rate: %d" % r.randrange(12, 20),
        "Oxygen saturation: %d%%" % r.randrange(95, 100), "Temperature: %.1f C" % r.uniform(36.3, 37.8),
        "History: %s" % c(["none", "none", "high blood pressure", "asthma", "migraine", "acid reflux", "anxiety"]),
        "Exam: %s" % c(["normal", "normal", "ECG normal", "mild tenderness, otherwise normal", "looks tired, otherwise normal"])])

def plane(r, i):
    c = r.choice; what, much = c(FINDING)
    return "\n".join(["Maintenance note #%d" % i, "", "Aircraft: twin-engine regional jet, tail N%dTX" % r.randrange(100, 990), "Departure in: %d minutes" % r.randrange(20, 90, 5),
        "Finding: %s" % what, "Measured: " + much % r.randrange(88, 106), "Seen before: %s" % c(["no", "yes, unchanged for 3 flights", "yes, a little less last week", "yes, twice this month"]),
        "Action taken: %s" % c(["none yet", "none yet", "cleaned and inspected again", "measured twice, same value", "photographed, entered in the log"]),
        "Cockpit warnings: %s" % c(["none", "one caution light, went out after a reset", "one caution light, still on"]), "Next full inspection: in %d flight hours" % r.randrange(10, 400, 10),
        "Weather on the route: %s" % c(["clear", "light rain", "crosswind near 20 knots", "light icing possible"])])

def legal(r, i):
    c = r.choice; a, b = r.sample(STAFF, 2); lawyer = c(LAWYER); way = c(["asks", "answers", "copied"])
    if way == "asks": who = a, lawyer, c(["nobody", b]); advice = c(["asked for in one line, the rest is business", "asked for, together with a business question", "not asked for, only facts for the lawyer"])
    elif way == "answers": who = lawyer, a, c(["nobody", b]); advice = c(["given in one line, the rest is business", "given, together with business advice", "none, only dates and costs"])
    else: who = a, b, lawyer; advice = c(["asked for in one line, the rest is business", "earlier advice repeated in one line", "none, lawyer copied for information"])
    return "\n".join(["E-mail #%d" % i, "", "From: %s" % who[0], "To: %s" % who[1], "Copied to: %s" % who[2], "Subject: %s" % c(SUBJECT), "Legal advice: %s" % advice,
        "Marked confidential: %s" % c(["yes", "no"]), "Forwarded outside the company: %s" % c(["no", "no", "yes, to an accountant", "yes, to a consultant", "yes, to the insurer", "yes, by mistake, called back the same day"]),
        "Sent: %d weeks %s the lawsuit began" % (r.randrange(2, 40), c(["before", "before", "after"]))])

def notes():
    out = {}
    for kind, make, seed, first, n in (("loan", loan, 1, 40000, 1000), ("er", er, 2, 7000, 700), ("er", er, 10, 10000, 6000), ("plane", plane, 3, 7000, 700), ("legal", legal, 4, 20000, 1000)):
        r = random.Random(seed)
        for i in range(first, first + n): out["%s-%d" % (kind, i)] = make(r, i)
    return out

if __name__ == "__main__":
    made = notes(); n = 0
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cases.jsonl"), encoding="utf-8") as f:
        for l in f:
            c = json.loads(l); n += 1
            if made.get(c["id"]) != c["note"]: raise SystemExit(c["id"] + ": not a note of this file")
    print("%d cases, all made by this file" % n)
