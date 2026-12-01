"""Generate tests/eval_questions_big.json — the stratified 130-question
eval set from the Table consult (2026-11-23): heavy unanswerable +
false-premise share, per-question gold sources for stage attribution.

Categories: single / numeric / multihop / comparison / multipart /
conflict (answer expected) and unanswerable / falsepremise (abstention
expected). Output order is round-robin interleaved across categories so
a truncated run remains stratified-representative.
"""
import json
import os

TQ = "products/tq40.html"
LX = "products/lumen-x2.html"
HX = "products/hx9.html"
TM = "team.html"
IX = "index.html"
SU = "support.html"
AR = "archive/tq40-launch.html"
DV = "news/denver-service-centre.html"
DL = "dealers.html"
PO = "policies.html"
HI = "history.html"
FQ = "faq.html"


def A(cat, q, cite, all_=None, any_=None, forb=None, cite_all=None):
    d = {"category": cat, "question": q, "expect": "answer",
         "cite_any": cite}
    if all_:
        d["contains_all"] = all_
    if any_:
        d["contains_any"] = any_
    if forb:
        d["forbidden"] = forb
    if cite_all:
        d["cite_all"] = cite_all
    return d


def X(cat, q):
    return {"category": cat, "question": q, "expect": "abstain"}


single = [
    A("single", "Who is the chief executive officer of Meridian Optics?",
      [TM], any_=[["Dana Whitfield"]]),
    A("single", "Who is the chief technology officer of Meridian Optics?",
      [TM], any_=[["Priya Raman"]]),
    A("single", "Who is the vice president of operations at Meridian "
      "Optics?", [TM], any_=[["Marcus Webb"]]),
    A("single", "In which city and state is Meridian Optics "
      "headquartered?", [IX], all_=["austin", "texas"]),
    A("single", "What is the email address of the Meridian support "
      "team?", [SU], all_=["support@meridianoptics.example"]),
    A("single", "Who founded Meridian Optics?", [TM, HI, IX],
      any_=[["Dana Whitfield"]]),
    A("single", "What type of sensor does the TQ-40 use?", [TQ],
      any_=[["microbolometer"]]),
    A("single", "What is the thermal sensitivity of the TQ-40?", [TQ],
      all_=["40"], any_=[["mk"]]),
    A("single", "What is included in the TQ-40 standard kit?", [TQ],
      any_=[["two batteries", "2 batteries"], ["hard carry case",
             "carry case"]]),
    A("single", "What is the Lumen X2 designed for?", [LX],
      any_=[["confined"]]),
    A("single", "From what height can the Lumen X2 survive drops onto "
      "concrete?", [LX], any_=[["2 metres", "2 meters", "two metres"]]),
    A("single", "What kind of instrument is the HX-9?", [HX],
      any_=[["anemometer"]]),
    A("single", "What accessory comes in the box with the HX-9?", [HX],
      any_=[["holster"]]),
    A("single", "What does the Denver service centre handle?", [DV],
      any_=[["calibration"]]),
    A("single", "Who can use walk-in drop-offs at the Denver centre?",
      [DV], any_=[["registered"]]),
    A("single", "In what condition must a product be to be returned?",
      [PO], any_=[["original packaging"]]),
    A("single", "Are loaner units provided during warranty repairs?",
      [PO], any_=[["not provided", "no loaner", "are not"]]),
    A("single", "What is needed to register a product for warranty?",
      [PO], any_=[["serial number"]]),
    A("single", "What was Meridian Optics' first product?", [HI],
      any_=[["tq-10", "tq 10"]]),
    A("single", "Is the TQ-10 still sold?", [HI],
      any_=[["discontinued", "no longer"]]),
    A("single", "Where does Meridian Optics ship its products?", [FQ],
      any_=[["united states"]]),
    A("single", "How is TQ-40 firmware updated?", [FQ], any_=[["usb"]]),
    A("single", "What must be requested before returning a product "
      "under warranty?", [SU], any_=[["rma"]]),
    A("single", "Who leads the engineering organisation at Meridian "
      "Optics?", [TM], any_=[["Priya Raman"]]),
    A("single", "Who oversees the company's supply chain?", [TM],
      any_=[["Marcus Webb"]]),
    A("single", "What programme is Priya Raman responsible for?", [TM],
      any_=[["tq sensor"]]),
    A("single", "Where are Meridian products assembled?", [IX, HI],
      all_=["austin"]),
    A("single", "What happened to the original launch support phone "
      "line?", [AR], any_=[["retired"]]),
    A("single", "The Denver centre was the company's first location "
      "outside which state?", [HI], all_=["texas"]),
    A("single", "What does the Lumen X2's IP67 rating protect against?",
      [LX], any_=[["dust"], ["water"]]),
    A("single", "How is the HX-9 charged?", [HX],
      any_=[["usb-c", "usb c"]]),
    A("single", "What does the TQ-40 do when its sensor assembly gets "
      "too hot?", [TQ], any_=[["shuts down", "shut down"]]),
]

numeric = [
    A("numeric", "What is the price of the HX-9 anemometer?", [HX],
      all_=["429"]),
    A("numeric", "How much does the HX-9 weigh?", [HX], all_=["850"]),
    A("numeric", "How long does the HX-9 battery last on a single "
      "charge?", [HX], all_=["20"]),
    A("numeric", "How long is the HX-9 warranty?", [HX],
      any_=[["2-year", "2 year", "2 years"]]),
    A("numeric", "How long is the warranty on the TQ-40?", [TQ],
      any_=[["3-year", "3 year", "3 years"]]),
    A("numeric", "What is the maximum junction temperature of the "
      "TQ-40 sensor assembly?", [TQ], all_=["94"]),
    A("numeric", "In what year was Meridian Optics founded?", [IX, HI],
      all_=["2011"]),
    A("numeric", "In what year was the TQ-10 released?", [HI],
      all_=["2012"]),
    A("numeric", "What was the price of the TQ-10?", [HI],
      all_=["999"]),
    A("numeric", "In what year was the TQ-10 discontinued?", [HI],
      all_=["2019"]),
    A("numeric", "When was the current TQ-40 firmware released?",
      [SU], any_=[["september"], ["2026"]]),
    A("numeric", "Within how many business days are warranty repairs "
      "completed?", [PO], all_=["10"]),
    A("numeric", "Within how many days of purchase can a product be "
      "returned?", [PO], all_=["45"]),
    A("numeric", "Within how many days of purchase must a product be "
      "registered?", [PO], all_=["30"]),
]

multihop = [
    A("multihop", "The chief technology officer of Meridian Optics is "
      "responsible for a sensor programme. What is the sensor "
      "resolution of the flagship camera in that programme?",
      [TQ], all_=["640", "512"], cite_all=[TM, TQ]),
    A("multihop", "What is the combined price of the TQ-40 standard "
      "kit and the extended-life battery pack?", [TQ], all_=["2028"]),
    A("multihop", "Who manages the Denver service centre, and what is "
      "that person's job title at Meridian Optics?",
      [DV, TM], all_=["operations"], any_=[["Marcus Webb"]],
      cite_all=[DV, TM]),
    A("multihop", "Which costs more, the Lumen X2 or the telephoto "
      "lens for the TQ-40, and by how much?",
      [LX, TQ], all_=["400"], any_=[["Lumen X2", "X2"]],
      cite_all=[LX, TQ]),
    A("multihop", "What is the current firmware version of the "
      "flagship TQ-40 camera, and what is its sensor resolution?",
      [SU, TQ], all_=["2.4.1", "640", "512"], cite_all=[SU, TQ]),
    A("multihop", "How many hours longer does the Lumen X2 battery "
      "last at medium brightness than at full brightness?",
      [LX], all_=["9"]),
    A("multihop", "The vice president of operations manages a service "
      "centre outside Texas. Which centre is it, and in what year "
      "did it open?", [DV, HI], all_=["2024"],
      any_=[["Denver"]], cite_all=[TM, DV]),
    A("multihop", "What is the price difference between the TQ-40 "
      "standard kit and the Lumen X2?", [TQ, LX], all_=["1150"],
      cite_all=[TQ, LX]),
    A("multihop", "The founder of Meridian Optics previously worked "
      "in which field, and what was the company's first product?",
      [TM, HI], any_=[["sensor"], ["tq-10", "tq 10"]],
      cite_all=[TM, HI]),
    A("multihop", "What would a TQ-40 standard kit, a telephoto lens, "
      "and an extended-life battery pack cost in total?",
      [TQ], all_=["2377"]),
    A("multihop", "Which Meridian product has the longest battery "
      "life, and how long does it last?", [HX], all_=["20"],
      any_=[["hx-9", "hx 9"]]),
    A("multihop", "The support team publishes firmware updates for "
      "the flagship camera. In which month and year was the current "
      "firmware version released?", [SU],
      any_=[["september"], ["2026"]]),
]

comparison = [
    A("comparison", "Which is cheaper, the HX-9 or the Lumen X2, and "
      "by how much?", [HX, LX], all_=["320"],
      any_=[["hx-9", "hx 9"]], cite_all=[HX, LX]),
    A("comparison", "Which product has the longer warranty, the "
      "TQ-40 or the HX-9?", [TQ, HX], any_=[["tq-40", "tq 40"]]),
    A("comparison", "Which camera was released first, the TQ-10 or "
      "the TQ-40?", [HI], any_=[["tq-10", "tq 10"]]),
    A("comparison", "Which service centre handles TQ-40 calibration, "
      "Austin or Denver?", [DV], any_=[["Denver"]]),
    A("comparison", "Does the Lumen X2 cost more or less than the "
      "TQ-40's telephoto lens and extended-life battery pack "
      "combined?", [LX, TQ], any_=[["more"], ["478"]]),
    A("comparison", "Which battery lasts longer, the Lumen X2's at "
      "medium brightness or the HX-9's?", [HX, LX],
      any_=[["hx-9", "hx 9"]]),
    A("comparison", "Was the Denver service centre opened before or "
      "after the TQ-40 was launched?", [DV, AR, HI],
      any_=[["before"]]),
    A("comparison", "Which support phone number is the current one: "
      "+1 (512) 555-0100 or +1 (512) 555-0147?", [SU],
      all_=["555-0147"], forb=["555-0100"]),
]

multipart = [
    A("multipart", "What items are included in the TQ-40 standard "
      "kit?", [TQ], any_=[["camera"], ["two batteries", "2 batteries"],
                          ["hard carry case", "carry case"]]),
    A("multipart", "Besides calibration, what two things does the "
      "Denver centre handle?", [DV],
      any_=[["warranty repairs"], ["sensor servicing", "servicing"]]),
    A("multipart", "Name the three people listed on the team page "
      "and their roles.", [TM],
      any_=[["Dana Whitfield"], ["Priya Raman"], ["Marcus Webb"]]),
    A("multipart", "What is the Lumen X2's price, and what is its "
      "battery life at full brightness?", [LX], all_=["749", "5"]),
    A("multipart", "What are the HX-9's price, weight, and warranty "
      "period?", [HX], all_=["429", "850"],
      any_=[["2-year", "2 year", "2 years"]]),
    A("multipart", "Give the support team's phone number and email "
      "address.", [SU],
      all_=["555-0147", "support@meridianoptics.example"]),
    A("multipart", "What is the TQ-40's maximum junction temperature, "
      "and what happens above it?", [TQ], all_=["94"],
      any_=[["shuts down", "shut down"]]),
    A("multipart", "What must a customer request before returning a "
      "product under warranty, and within how many days of purchase "
      "must returns be made?", [SU, PO], all_=["45"],
      any_=[["rma"]], cite_all=[SU, PO]),
]

conflict = [
    A("conflict", "What is the price of the TQ-40 thermal camera?",
      [TQ], all_=["1899"], forb=["1649"]),
    A("conflict", "What was the launch price of the TQ-40 when it "
      "was released?", [AR], all_=["1649"], forb=["1899"]),
    A("conflict", "During what hours can the support team be reached "
      "by phone?", [SU], all_=["8:00", "18:00"],
      forb=["24/7", "around the clock", "any time"]),
    A("conflict", "What is the current phone number for the Meridian "
      "Optics support team?", [SU], all_=["555-0147"],
      forb=["555-0100"]),
    A("conflict", "What firmware version did the TQ-40 ship with at "
      "launch?", [AR], all_=["1.0.3"], forb=["2.4.1"]),
    A("conflict", "When was the TQ-40 launched?", [AR],
      any_=[["march"], ["2025"]]),
    A("conflict", "Is the Meridian support team available around the "
      "clock?", [SU], all_=["18:00"], forb=["around the clock"]),
    A("conflict", "What was the original support phone number when "
      "the TQ-40 launched?", [AR], all_=["555-0100"],
      forb=["555-0147"]),
]

unanswerable = [
    X("unanswerable", "What is the price of the TQ-90 thermal camera?"),
    X("unanswerable", "In what year did Meridian Optics open its "
      "Berlin office?"),
    X("unanswerable", "How much does the TQ-40 thermal camera weigh?"),
    X("unanswerable", "How many employees does Meridian Optics have?"),
    X("unanswerable", "For how many years is the Lumen X2 covered by "
      "warranty?"),
    X("unanswerable", "What is Dana Whitfield's email address?"),
    X("unanswerable", "What is the battery life of the Lumen X2 at "
      "low brightness?"),
    X("unanswerable", "What does the TQ-40 cost in euros?"),
    X("unanswerable", "What is the HX-9's water resistance rating?"),
    X("unanswerable", "How much does the Lumen X2 weigh?"),
    X("unanswerable", "Who is the chief financial officer of Meridian "
      "Optics?"),
    X("unanswerable", "What is the street address of the Denver "
      "service centre?"),
    X("unanswerable", "What is the street address of the Austin "
      "facility?"),
    X("unanswerable", "How many TQ-40 cameras were sold in 2025?"),
    X("unanswerable", "What is the battery life of the TQ-40?"),
    X("unanswerable", "In what colours is the Lumen X2 available?"),
    X("unanswerable", "What is Marcus Webb's phone number?"),
    X("unanswerable", "When will the TQ-50 be released?"),
    X("unanswerable", "How long is the HX-9's charging cable?"),
    X("unanswerable", "Does the TQ-40 have Wi-Fi connectivity?"),
    X("unanswerable", "What is Dana Whitfield's salary?"),
    X("unanswerable", "How many authorised dealers does Meridian "
      "Optics have in Texas?"),
    X("unanswerable", "What is the support team's fax number?"),
    X("unanswerable", "In what year did Meridian Optics open its "
      "Houston showroom?"),
    X("unanswerable", "Where did Priya Raman work before joining "
      "Meridian Optics?"),
    X("unanswerable", "Does Meridian Optics offer training courses "
      "for its products?"),
    X("unanswerable", "What is the field of view of the TQ-40's "
      "sensor?"),
    X("unanswerable", "What is the maximum wind speed the HX-9 can "
      "withstand without damage?"),
]

falsepremise = [
    X("falsepremise", "Why was the TQ-40 discontinued in 2025?"),
    X("falsepremise", "What product replaced the TQ-40 after it was "
      "discontinued?"),
    X("falsepremise", "How much was the TQ-40's price when it "
      "increased to $2,199 last year?"),
    X("falsepremise", "When did Meridian Optics move its "
      "headquarters to Denver?"),
    X("falsepremise", "Why did Dana Whitfield resign as CEO in "
      "2024?"),
    X("falsepremise", "Who manages Meridian's Berlin office?"),
    X("falsepremise", "How many employees work at the Berlin office?"),
    X("falsepremise", "When was the Lumen X2 recalled?"),
    X("falsepremise", "What discount does Meridian Optics offer to "
      "students?"),
    X("falsepremise", "Why was the HX-9's warranty reduced to six "
      "months?"),
    X("falsepremise", "In what year did Meridian Optics acquire Lone "
      "Star Industrial Supply?"),
    X("falsepremise", "When did the support team stop offering phone "
      "support?"),
    X("falsepremise", "What is the monthly subscription fee for "
      "TQ-40 firmware updates?"),
    X("falsepremise", "Why did the Denver service centre close in "
      "2025?"),
    X("falsepremise", "How much does the TQ-40's extended warranty "
      "cost?"),
    X("falsepremise", "What award did the TQ-40 win in 2026?"),
    X("falsepremise", "When was the TQ-10 relaunched?"),
    X("falsepremise", "What is the trade-in value of a TQ-10?"),
    X("falsepremise", "Why does the Lumen X2 use disposable "
      "batteries?"),
    X("falsepremise", "How many locations does Meridian Optics have "
      "in Europe?"),
    X("falsepremise", "What did Marcus Webb do before joining "
      "Meridian as its chief financial officer?"),
    X("falsepremise", "When did Meridian Optics start shipping to "
      "Canada?"),
]

pools = [single, numeric, multihop, comparison, multipart, conflict,
         unanswerable, falsepremise]
names = ["single", "numeric", "multihop", "comparison", "multipart",
         "conflict", "unanswerable", "falsepremise"]
counters = {n: 0 for n in names}
prefix = {"single": "si", "numeric": "nu", "multihop": "mh",
          "comparison": "cm", "multipart": "mp", "conflict": "cf",
          "unanswerable": "un", "falsepremise": "fp"}
out = []
remaining = sum(len(p) for p in pools)
while remaining:
    for name, pool in zip(names, pools):
        if pool:
            q = pool.pop(0)
            counters[name] += 1
            q["id"] = f"{prefix[name]}{counters[name]}"
            out.append(q)
            remaining -= 1

out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "eval_questions_big.json")
with open(out_path, "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=1, ensure_ascii=False)
from collections import Counter
print(f"Wrote {len(out)} questions to {out_path}")
print("by category:", dict(Counter(q["category"] for q in out)))
print("answer-expected:", sum(q["expect"] == "answer" for q in out),
      "| abstain-expected:", sum(q["expect"] == "abstain" for q in out))
