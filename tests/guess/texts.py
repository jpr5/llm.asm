"""The kinds of requests that guess-ahead is measured with (tests/guess/bench.py)."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "../..")


def doc(name, start, n):
    s = open(os.path.join(ROOT, name), encoding="utf-8").read()
    at = s.index(start)
    return s[at:at + n]


CODE = '''import csv


class Account:
    def __init__(self, owner, balance=0):
        self.owner = owner
        self.balance = balance
        self.history = []

    def deposit(self, amount):
        if amount <= 0:
            raise ValueError("amount must be positive")
        self.balance += amount
        self.history.append(("deposit", amount))

    def withdraw(self, amount):
        if amount <= 0:
            raise ValueError("amount must be positive")
        if amount > self.balance:
            raise ValueError("not enough money")
        self.balance -= amount
        self.history.append(("withdraw", amount))

    def save(self, path):
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            for kind, amount in self.history:
                w.writerow([self.owner, kind, amount])
'''

PEOPLE = "; ".join("%s %s, born %d in %s, works as %s" % p for p in [
    ("Ada", "Moreno", 1984, "Lima", "an engineer"), ("Tom", "Becker", 1991, "Bonn", "a nurse"),
    ("Yuki", "Tanaka", 1978, "Osaka", "a pilot"), ("Lena", "Novak", 1969, "Brno", "a baker"),
    ("Omar", "Haddad", 1995, "Amman", "a teacher"), ("Ruth", "Klein", 1958, "Haifa", "a judge"),
    ("Ivan", "Petrov", 1988, "Varna", "a welder"), ("Mia", "Larsen", 2001, "Bergen", "a student")])

TOOLS = '''You can call these functions. Answer with one JSON object a line and nothing else:
{"name": "get_weather", "arguments": {"city": string, "unit": "celsius" | "fahrenheit"}}
{"name": "book_table", "arguments": {"restaurant": string, "people": integer, "time": string}}
{"name": "send_message", "arguments": {"to": string, "text": string}}
'''

TEXTS = {
    "prose": "Write a short story about a lighthouse keeper who finds a letter in a bottle.",
    "code": "Write a Python class for a priority queue on a binary heap, with push, pop, peek and a decrease_key method, and unit tests for it.",
    "edit": "Here is a file:\n```python\n" + CODE + "```\nAdd a method transfer(self, other, amount) and write the whole file again.",
    "json": "Turn this list into a JSON array of objects with the keys first_name, last_name, born, city and job. Only the JSON. " + PEOPLE + ".",
    "summary": "Summarize this text in about ten sentences, with its own terms:\n\n" + doc("docs/USAGE.md", "#", 9000),
    "tools": TOOLS + "What's the weather in Oslo, Lima and Osaka in celsius? Book a table for four at Da Enzo at 19:30, and tell Ruth, Omar and Lena by message that dinner is at Da Enzo at 19:30.",
}
# How an answer starts where two engines are compared: one that is laid out in another way repeats more, or less
STARTS = {
    "code": "```python\nclass PriorityQueue:\n    def __init__(self):\n",
    "edit": "```python\nimport csv\n\n\nclass Account:\n",
    "json": '[\n  {\n    "first_name": "',
    "json1": '[{"first_name":"',
    "tools": '{"name": "get_weather", "arguments": {"city": "',
}
