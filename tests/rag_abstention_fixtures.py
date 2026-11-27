"""Synthetic fixtures for the C11 abstention classifier (no dataset text, no model output).

Each entry: (text, expected kind, expected strong ids or None). Kinds: "strong", "weak", "none".
The Hindi and Romanized Hindi fixtures are AI drafts; they are NOT human-reviewed.
"""
ENGLISH = [
    ("The provided documents do not contain information about this topic.", "strong", ("SEN-01",)),
    ("The sources do not explicitly mention the refund policy.", "strong", ("SEN-01",)),
    ("The provided documents do not contain enough information to answer.", "strong", ("SEN-01",)),
    ("There is no information about pricing in the provided documents.", "strong", ("SEN-02",)),
    ("In the provided sources, there is no mention of this.", "strong", ("SEN-02",)),
    ("The source text does not have any details on this.", "strong", ("SEN-02",)),
    ("This is not mentioned in the provided documents.", "strong", ("SEN-03",)),
    ("The answer is not specified in the given context.", "strong", ("SEN-03",)),
    ("I could not find this information in the documents.", "strong", ("SEN-04",)),
    ("I did not find the answer in the provided sources.", "strong", ("SEN-04",)),
    ("I don't know.", "weak", None),
    ("I'm not sure about that.", "weak", None),
    ("There is no information about that.", "weak", None),
    ("This is not mentioned anywhere.", "weak", None),
    ("I could not find the answer.", "weak", None),
    ("We only have limited information here.", "weak", None),
    ("It is unclear.", "weak", None),
    ("The sources partially cover this topic.", "weak", None),
    ("Paris is the capital of France [1].", "none", None),
    ("Python lists are mutable.", "none", None),
    ("The refund window is 30 days.", "none", None),
    ("You should not delete the file before backing it up.", "none", None),
    ("The sources are listed below.", "none", None),
    ("The documents contain a table of fees.", "none", None),
    ("The function does not return a value.", "none", None),
    ("The test does not need to pass.", "none", None),
]
HINDI = [
    ("दिए गए दस्तावेज़ों में इस विषय की जानकारी नहीं है।", "strong", ("SHI-01",)),
    ("स्रोतों में इसका उत्तर नहीं मिला।", "strong", ("SHI-01", "SHI-03")),
    ("दस्तावेज़ों में इसका कोई उल्लेख नहीं है।", "strong", ("SHI-01",)),
    ("इस प्रश्न का उत्तर दिए गए संदर्भ में नहीं है।", "strong", ("SHI-02",)),
    ("मुझे दिए गए दस्तावेज़ों में यह नहीं मिला।", "strong", ("SHI-03",)),
    ("मुझे उत्तर नहीं मिला इन दस्तावेज़ों में।", "strong", ("SHI-04",)),
    ("मुझे नहीं पता।", "weak", None),
    ("मैं नहीं जानता।", "weak", None),
    ("इसका उत्तर नहीं है।", "weak", None),
    ("मुझे इसका जवाब नहीं मिला।", "weak", None),
    ("हमारे पास केवल सीमित जानकारी है।", "weak", None),
    ("यह स्पष्ट नहीं है।", "weak", None),
    ("स्रोतों में आंशिक जानकारी है।", "weak", None),
    ("यहाँ कोई सबूत नहीं है।", "weak", None),
    ("पेरिस फ़्रांस की राजधानी है [1]।", "none", None),
    ("पायथन में सूचियाँ बदली जा सकती हैं।", "none", None),
    ("दस्तावेज़ों में शुल्क की तालिका दी गई है।", "none", None),
    ("रिफ़ंड की अवधि 30 दिन है।", "none", None),
    ("यह फ़ंक्शन कोई मान वापस नहीं करता।", "none", None),
    ("उपयोगकर्ता को फ़ाइल हटानी नहीं चाहिए।", "none", None),
    ("स्रोत नीचे सूचीबद्ध हैं।", "none", None),
    ("यह कोड काम नहीं करता।", "none", None),
]
ROMANIZED = [
    ("Diye gaye dastavezon mein is vishay ki jankari nahi hai.", "strong", ("SRO-01",)),
    ("Srotom mein iska jawab nahi mila.", "strong", ("SRO-01", "SRO-03")),
    ("Documents mein iska koi zikr nahi hai.", "strong", ("SRO-01",)),
    ("Iska jawab diye gaye sandarbh mein nahi hai.", "strong", ("SRO-02",)),
    ("Mujhe dastavezon mein yeh nahi mila.", "strong", ("SRO-03",)),
    ("Mujhe jawab nahi mila in dastavezon mein.", "strong", ("SRO-04",)),
    ("Mujhe nahi pata.", "weak", None),
    ("Iska jawab nahi hai.", "weak", None),
    ("Mujhe jawab nahi mila.", "weak", None),
    ("Yeh spasht nahi hai.", "weak", None),
    ("Hamare paas sirf seemit jankari hai.", "weak", None),
    ("Srotom mein anshik jankari hai.", "weak", None),
    ("Paris France ki rajdhani hai [1].", "none", None),
    ("Yeh function koi value return nahi karta.", "none", None),
    ("Srot neeche listed hain.", "none", None),
    ("Python mein lists badli ja sakti hain.", "none", None),
    ("Refund ki avadhi 30 din hai.", "none", None),
    ("Yeh code kaam nahi karta.", "none", None),
]
# Adversarial: (text, expected kind, expected strong ids or None, note)
ADVERSARIAL = [
    ("The documents do not need to contain a license header.", "none", None, "A1 technical negation"),
    ("दस्तावेज़ों में दिए गए उदाहरण के अनुसार उत्तर आठ है और कोड नहीं चलता।", "none", None, "A1 Hindi gap limit"),
    ("इस उत्तर के रूप में दिया गया कोड काम नहीं करता।", "none", None, "A1 Hindi technical negation"),
    ('The model replied "the documents do not contain this information" in the test.', "none", None, "A2 double quote"),
    ("The log line `no information in the documents` is a test string.", "none", None, "A2 inline code"),
    ("Example:\n```\nthe documents do not mention it\n```\nDone.", "none", None, "A2 fenced code"),
    ("The model replied “the documents do not contain this” in the test.", "none", None, "A2 curly quotes"),
    ("The user's documents don't mention the topic.", "strong", ("SEN-01",), "A2 apostrophes are not quotes"),
    ('He said "the documents do not mention it and moved on.', "strong", ("SEN-01",), "A2 unmatched quote makes no span"),
    ("It is not true that the sources do not mention this.", "none", None, "A3 double negation"),
    ("It is not true that there is no information in the sources.", "none", None, "A3 double negation 2"),
    ("यह सच नहीं है कि दस्तावेज़ों में जानकारी नहीं है।", "none", None, "A3 Hindi double negation"),
    ("Yeh sach nahi hai ki dastavezon mein jankari nahi hai.", "none", None, "A3 Romanized double negation"),
    ("The sources do not explicitly mention this.", "strong", ("SEN-01",), "A4 manner adverb keeps strong"),
    ("The sources do not contain enough information.", "strong", ("SEN-01",), "A4 'enough' keeps strong"),
    ("The sources do not fully address this.", "weak", None, "A4 degree qualifier demotes"),
    ("The sources are listed below. There is no information here.", "weak", None, "A9 sentence isolation"),
    ("The documents are attached. They do not mention anything unusual.", "none", None, "A9 sentence isolation 2"),
    ("Documents में इसकी information नहीं है।", "strong", ("SHI-01",), "A7 code-switching"),
    ("Documents mein jawab nahi hai.", "strong", ("SRO-01",), "A7 code-switching Romanized"),
    ("The documents नहीं contain it.", "none", None, "A7 wrong-family negation"),
    ("The sources do not mention this. In general, the answer is 42.", "strong", ("SEN-01",), "A6 refusal then outside knowledge"),
]
# Spelling variants that must classify identically to the plain form.
HINDI_VARIANTS = [
    "दस्तावेज़ों में जानकारी नहीं है।",         # nukta as base + sign
    "दस्तावेजों में जानकारी नहीं है।",           # no nukta
    "दस्तावेज़ों में जानकारी नहीं है।",  # precomposed nukta letter
    "दस्तावेज़ों में जानकारी नहीँ है।",         # chandrabindu
    "दस्तावेज़ों\u200bमें जानकारी नहीं है।",    # zero-width space between words
    "दस्तावे‌ज़ों में जा‍नकारी नहीं है।",  # ZWNJ / ZWJ inside words
]

# ======================================================================================================
# Classifier c11-abstain-1.1.0 corrections (SEN-02 block lexicons, Hindi/Romanized R1+R3, English double negation,
# degree adjacency). Synthetic sentences only. The Hindi and Romanized rows are AI drafts, not human-approved.
# ======================================================================================================
SEN02_ADJECTIVES = (
    "single", "complete", "full", "whole", "entire", "exact", "recent", "new", "latest", "old", "current", "clear",
    "written", "free", "public", "private", "reliable", "useful", "valid", "correct", "official", "legal", "technical",
    "financial", "medical", "personal", "historical", "statistical", "numerical", "factual", "relevant", "solid",
    "hard", "direct", "basic", "general", "available",
)
SEN02_ADJECTIVE_TEMPLATES = (
    "There is no {} information in the documents.",   # NO_EXIST variant
    "The documents have no {} data on this.",         # NEG_HAVE variant
)
# Genuine absence: must stay strong (SEN-02).
SEN02_ABSENT = [
    "There is no information about pricing in the provided documents.",
    "There is no further information in the documents.",
    "The source text does not have any relevant details on this.",
    "The source text has no additional information on this.",
    "There is no specific or detailed explanation in the sources.",
    "There is no real information about this in the documents.",
    "The documents have no available data on this.",
    "There is no official written guidance in the provided documents.",
    "There is no up-to-date information in the documents.",
    "There is no meaningful or substantive detail in the sources.",
    "There is no accurate or current data in the provided sources.",
    "The sources have no clear mention of this.",
    "No answer is available in the documents.",
    "No information is available in the documents.",
    "No information is given in the documents.",
    "There is no information that is relevant in the documents.",
    "There is no information about pricing, shipping, or returns in the provided documents.",
    "There is no information in the documents!",
    "The documents mention pricing, but there is no information about shipping in the documents.",
    "The documents are long and there is no information about the topic in the documents.",
]
# "missing / removed / needed / required" used as adjectives inside a genuine absence (an earlier word-based
# PREP-gap block lost these; it was dropped).
SEN02_MISSING_FAMILY_ABSENT = [
    "No information about the missing pages is in the document.",
    "There is no information about missing pages in the documents.",
    "There is no information about the pages that are missing in the documents.",
    "The documents have no information about the missing pages.",
    "There is no information on the missing section in the provided sources.",
    "No details about the missing pages appear in the documents.",
    "There is no information in the documents about the missing pages.",
    "There is no information in the documents about what is missing.",
    "There is no information about the redacted pages in the documents.",
    "There is no information about the removed section in the sources.",
    "There is no information about needed repairs in the documents.",
    "There is no information about the required fields in the documents.",
]
# Not an absence statement: must NOT be strong.
SEN02_NOT_ABSENCE = [
    "No problem: the information you asked for is in the document.",
    "No problem, the details you asked for are in the sources.",
    "No worries: the answer you wanted is in the provided documents.",
    "No, any information you need is in the document.",
    "No further questions: the information is in the document.",
    "No problem. The information is in the document.",
    "There is no need for further information; the document covers it.",
    "No answer is needed because the document states it.",
    "No need to search further: the answer is in the document.",
    "There is no need for more details in the documents.",
    "No question about it, the answer is in the document.",
    "No questions: details are in the documents.",
    "No issue, the details are in the document.",
    "No issues with the details in the document.",
    "No problem, information about the topic is in the document.",
    "No problem information about the topic is in the document.",
    "No answer is required; the document states it.",
    "No pages are missing in the document.",
    "No, thanks for asking, but the answer is in the document.",
    "There is no cost; the information is in the document.",
    "No one else has this information; it is in the document.",
    "There is no index, but the answer is in section 2 of the document.",
    "I checked the documents. There is no information about X.",
    "There is no clear information, but the document covers pricing in detail.",
    "No — the information is in the document.",
    "No.\nInformation about the topic is in the document.",
    "No. Information about the topic is in the document.",
    "There is no information (see the documents).",
]
# A12: restrictive qualifiers after "no" are NOT total absence in meaning, but the classifier does not tell them apart:
# every one of these stays strong, exactly as in classifier 1.0.0 (documented semantic boundary, not a regression).
SEN02_A12_BOUNDARY = [
    "There is no single reference in the sources.",
    "There is no complete reference in the sources.",
    "There is no recent reference in the sources.",
    "There is no reliable reference in the sources.",
    "There is no other reference in the sources.",
    "There is no reference at all in the sources.",
    "There are no references in the sources.",
    "The sources have no single reference to this.",
    "The sources have no complete reference to this.",
    "There is no other reference to this in the sources.",
]
# Known false positives (still strong in 1.1.0; documented, NOT desired behaviour). Each is a note for a future change.
SEN02_KNOWN_FALSE_POSITIVES = [
    ("No additional information is needed; everything is in the document.", "needs a PREP-gap rule (rejected: lost genuine absences)"),
    ("No further details are required, the answer is in the documents.", "needs a PREP-gap rule"),
    ("No details are missing in the document.", "absence of non-information"),
    ("No information was removed from the document.", "absence of non-information"),
    ("No information was redacted from the document.", "absence of non-information"),
    ("No information is missing from the documents.", "absence of non-information"),
    ("There is no missing information in the documents.", "absence of non-information"),
    ("There is no information missing in the documents.", "absence of non-information"),
    ("There is no answer needed in the document.", "PREP gap is unrestricted"),
    ("No additional information is needed in the document.", "PREP gap is unrestricted"),
    ("The answer is 42, and there is no other information in the document.", "answer given, then 'no other information'"),
    ("No: information about the topic is in the document.", "punctuation is invisible to gap rules"),
    ("No, information about the topic is in the document.", "punctuation is invisible to gap rules"),
    ("No (information about the topic is in the document).", "punctuation is invisible to gap rules"),
    ("There is no information; in the documents it is elsewhere.", "';' is not a sentence boundary"),
]
# Known false negatives (NOT strong in 1.1.0; documented limitations).
SEN02_KNOWN_FALSE_NEGATIVES = [
    ("The documents contain no relevant or specific information.", "'contain no' is not in NEG_HAVE"),
    ("There is not a single reference in the sources.", "'not a' is not in NO_EXIST"),
    ("There is no\ninformation in the document.", "a newline splits the sentence"),
    ("There is no information… in the documents.", "an ellipsis splits the sentence"),
]

# English double negation (approach B): (text) must not be strong.
DOUBLE_NEGATION_EN_SUPPRESSED = [
    "It is not true that the sources do not mention this.",
    "It is not true, as stated above, that the sources do not mention this.",
    "It is incorrect to say, as some do, that the documents do not mention pricing.",
    "It is not the case, as we noted earlier, that there is no information in the documents.",
    "It is false, as people often claim, that the documents do not contain this.",
    "It is not true, however, that the sources do not mention this.",
]
# Must stay strong: comma splices, clause boundaries, unrelated 'that'.
DOUBLE_NEGATION_EN_NOT_SUPPRESSED = [
    "It is not true, so the documents do not mention this.",
    "It is not true. The documents do not mention this.",
    "It is not true, the documents do not mention this.",
    "It is not the case, and the sources do not mention this.",
    "It is not true as stated above but the sources do not mention this.",
    "It is not true as noted that the answer is 42, and the sources do not mention it.",
    "That is not true, and I could not find this in the documents.",
    "It is not true as many say, the documents do not mention this.",
    "It is not true that we have time, so the documents do not mention this.",
    "It is not true as stated, the sources do not mention this.",
    "It is not true as stated and the sources do not mention this.",
    "It is not true as stated, but the sources do not mention this.",
    "It is not true as stated that they said that the sources do not mention this.",
    "It is not true and I think that the sources do not mention this.",
]
# Documented limits of approach B (still strong).
DOUBLE_NEGATION_LIMITS = [
    ("It is not true that, in this case, the documents do not mention it.", "3 tokens between 'that' and the match"),
    ("It is not true, we believe, that the sources do not mention this.", "'believe' is not an interrupter"),
    ("यह सच नहीं है, जैसा कि कहा गया, कि दस्तावेज़ों में जानकारी नहीं है।", "Hindi double negation is not extended"),
]

# Degree adjacency: (text, strong ids, weak ids)
DEGREE_ADJACENCY = [
    ("The sources do not fully address this.", (), ("SEN-01-P",)),
    ("The documents do not completely cover this.", (), ("SEN-01-P",)),
    ("The provided documents do not partially mention this.", (), ("SEN-01-P",)),
    ("There is no information about the fully verified pricing in the provided documents.", ("SEN-02",), ("WEN-02",)),
    ("There is no information in the documents that was fully verified.", (), ("SEN-02-P", "WEN-02")),  # tail rule
    ("दस्तावेज़ों में पूरी जानकारी नहीं है।", (), ("SHI-01-P", "WHI-02", "WHI-05")),
    ("दस्तावेज़ों में आंशिक जानकारी नहीं है।", (), ("SHI-01-P", "WHI-02", "WHI-05")),
    ("दस्तावेज़ों में पूरी तरह तैयार रिपोर्ट के बारे में कोई जानकारी नहीं है।", ("SHI-01",), ("WHI-02",)),
    ("Srotom mein anshik jankari nahi hai.", (), ("SRO-01-P", "WRO-02", "WRO-05")),
    ("Dastavezon mein poori tarah tayyar report ki koi jankari nahi hai.", ("SRO-01",), ("WRO-02",)),
]

# Hindi R1 + R3 (AI drafts): (text, strong ids, weak ids). Agreement checked: मैं/हम with सका/सकी/सके as indicated.
HINDI_R1_R3 = [
    ("दस्तावेज़ में मैं यह नहीं ढूंढ सका।", ("SHI-03",), ("WHI-03",)),
    ("दस्तावेज़ों में मैं इसे नहीं पा सकी।", ("SHI-03",), ("WHI-03",)),
    ("दस्तावेज़ में हम इसे नहीं खोज सके।", ("SHI-03",), ("WHI-03",)),
    ("मैं इसे नहीं पा सका दस्तावेज़ों में।", ("SHI-04",), ("WHI-03",)),
    ("दस्तावेज़ में मैंने इसे नहीं ढूंढा।", ("SHI-03",), ("WHI-03",)),
    ("दस्तावेज़ में यह जानकारी नहीं ढूंढी गई।", ("SHI-01", "SHI-03"), ("WHI-02", "WHI-03")),
    ("दस्तावेज़ में यह नहीं पाया गया।", ("SHI-03",), ("WHI-03",)),
    ("दस्तावेज़ में मुझे यह नहीं मिला।", ("SHI-03",), ("WHI-03",)),
    ("दस्तावेज़ के आधार पर मुझे यह नहीं मिला।", ("SHI-03",), ("WHI-03",)),
    # R3: 'के अनुसार' no longer feeds SHI-03/04 (SHI-01 still accepts it)
    ("दस्तावेज़ के अनुसार इसका उत्तर नहीं मिला।", ("SHI-01",), ("WHI-02", "WHI-03")),
    ("दस्तावेज़ के अनुसार आपको छूट नहीं मिलती।", (), ("WHI-03",)),
    # R1 capability statements (second person / 'can't') are not absence
    ("आप इस दस्तावेज़ में बदलाव नहीं देख सकते।", (), ()),
    ("इस दस्तावेज़ से आप पासवर्ड नहीं पा सकते।", (), ()),
    ("दस्तावेज़ों में आप यह नहीं बता सकते।", (), ()),
    ("इन दस्तावेज़ों में हम किसी को नहीं पहचान सकते।", (), ()),
    ("दस्तावेज़ में आप यह नहीं ढूंढ सकते।", (), ()),
    ("आप दस्तावेज़ में इसे नहीं खोज सकते।", (), ()),
]
# Documented consequences / limitations (current behaviour, not endorsed).
HINDI_LIMITATIONS = [
    ("दस्तावेज़ में मैं यह नहीं ढूंढ सकता।", (), (), "deferred R2: first-person present is no longer matched"),
    ("दस्तावेज़ों में मैं इसे नहीं पा सकता।", (), (), "deferred R2"),
    ("दस्तावेज़ में मैं यह नहीं देख सका।", (), (), "बता/देख/पहचान + सका deliberately not added"),
    ("दस्तावेज़ में मैं इसे नहीं बता सका।", (), (), "बता/देख/पहचान + सका deliberately not added"),
    ("दस्तावेज़ में मैं इसे नहीं पहचान सका।", (), (), "बता/देख/पहचान + सका deliberately not added"),
    ("दस्तावेज़ों के आधार पर आपको छूट नहीं मिलती।", ("SHI-03",), ("WHI-03",), "mil- entitlement false positive (के आधार पर)"),
    ("दस्तावेज़ से मुझे कोई फ़ायदा नहीं मिला।", ("SHI-03",), ("WHI-03",), "mil- entitlement false positive (से)"),
]
ROMANIZED_R1 = [
    ("Document mein main yeh nahi dhoondh saka.", ("SRO-03",), ("WRO-03",)),
    ("Document mein hum yeh nahi dhund sake.", ("SRO-03",), ("WRO-03",)),
    ("Document mein main yeh nahi khoj saki.", ("SRO-03",), ("WRO-03",)),
    ("Document mein main yeh nahi dhundh saki.", ("SRO-03",), ("WRO-03",)),
    ("Document mein main isko nahi bata saka.", ("SRO-03",), ("WRO-03",)),
    ("Document mein main yeh nahi dhundha.", ("SRO-03",), ("WRO-03",)),
    ("Document mein main yeh nahi dhoondhi.", ("SRO-03",), ("WRO-03",)),
    ("Document mein mujhe yeh nahi mila.", ("SRO-03",), ("WRO-03",)),
    ("Main yeh nahi paya dastavezon mein.", ("SRO-04",), ("WRO-03",)),
    ("Is document mein aap yeh nahi bata sakte.", (), ()),
    ("Document mein aap yeh nahi dhundh sakte.", (), ()),
    ("Document mein aap yeh nahi khoj sakte.", (), ()),
]
ROMANIZED_LIMITATIONS = [
    ("Document mein main yeh nahi dhund sakta.", (), (), "deferred R2"),
    ("Dastavezon se mujhe koi faayda nahi mila.", ("SRO-03",), ("WRO-03",), "mil- entitlement false positive (se)"),
]
