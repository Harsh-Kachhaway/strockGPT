import json
import os
import random
from collections import Counter

# 1. ENGLISH WORDBANK (~500 words)
ENG_CALIBRATION = [
    "man", "sun", "moon", "more", "case", "run", "zoom", "noon", "wax", "exam",
    "mean", "name", "over", "once", "same", "near", "warm", "zero", "room", "corn",
]

ENG_LOWER = [
    # Common high-frequency words + pangram + bigrams/trigrams + double letters
    "the", "quick", "brown", "fox", "jumps", "lazy", "dog", "pack", "my", "box",
    "with", "five", "dozen", "liquor", "jugs", "sphinx", "black", "quartz", "judge", "vow",
    "and", "for", "are", "but", "not", "you", "all", "can", "had", "her",
    "was", "one", "our", "out", "day", "get", "has", "him", "his", "how",
    "its", "may", "new", "now", "old", "see", "two", "way", "who", "boy",
    "did", "she", "use", "word", "work", "time", "year", "back", "call", "came",
    "each", "even", "find", "from", "give", "good", "hand", "have", "here", "high",
    "home", "into", "just", "keep", "kind", "know", "last", "left", "life", "like",
    "line", "live", "long", "look", "made", "make", "many", "most", "move", "much",
    "must", "need", "next", "only", "open", "part", "play", "read", "real", "right",
    "said", "say", "seem", "show", "side", "some", "soon", "such", "take", "tell",
    "than", "that", "them", "then", "they", "this", "turn", "very", "want", "well",
    "went", "were", "what", "when", "will", "with", "year", "your", "about", "after",
    "again", "being", "below", "between", "could", "every", "first", "found", "great", "house",
    "large", "learn", "light", "little", "might", "never", "night", "often", "order", "other",
    "paper", "place", "plant", "point", "quiet", "quite", "river", "round", "shape", "short",
    "small", "sound", "spell", "start", "state", "still", "story", "study", "table", "thing",
    "think", "three", "under", "water", "where", "which", "while", "world", "would", "write",
    "young", "always", "animal", "answer", "around", "because", "before", "better", "bright", "change",
    "circle", "clever", "cloudy", "coffee", "common", "corner", "create", "credit", "design", "dinner",
    "dollar", "double", "dream", "driver", "during", "easily", "effect", "energy", "engine", "enough",
    "escape", "example", "expect", "export", "family", "famous", "father", "fellow", "figure", "finger",
    "finish", "flower", "follow", "forest", "forget", "friend", "future", "garden", "gentle", "glance",
    "golden", "ground", "growth", "guitar", "handle", "happen", "health", "heaven", "helpful", "hidden",
    "history", "holiday", "honest", "horror", "hungry", "impact", "import", "income", "inside", "invent",
    "island", "jacket", "joined", "jungle", "keeper", "kernel", "keypad", "kitchen", "knight", "ladder",
    "laptop", "latest", "launch", "leader", "length", "letter", "liquid", "listen", "little", "lonely",
    "lovely", "luxury", "magnet", "manage", "manner", "market", "master", "matter", "medium", "memory",
    "mental", "method", "middle", "mirror", "mobile", "modern", "moment", "monkey", "mother", "motion",
    "moving", "museum", "myself", "narrow", "nation", "native", "nature", "nearby", "needle", "nobody",
    "normal", "notice", "number", "object", "office", "online", "orange", "origin", "output", "oxygen",
    "palace", "parent", "pencil", "people", "period", "person", "phrase", "planet", "player", "please",
    "plenty", "pocket", "poetry", "polish", "portal", "poster", "powder", "prefer", "pretty", "prince",
    "profit", "prompt", "proper", "public", "purple", "puzzle", "python", "quaint", "quartz", "rabbit",
    "random", "rather", "reason", "record", "reduce", "reform", "regard", "region", "remain", "remark",
    "remote", "repair", "repeat", "report", "rescue", "result", "return", "reveal", "review", "reward",
    "rhythm", "ribbon", "rocket", "rubber", "runner", "rustic", "safety", "sample", "school", "screen",
    "script", "search", "season", "second", "secret", "select", "senior", "series", "server", "shadow",
    "shared", "shield", "signal", "silent", "silver", "simple", "simply", "single", "sister", "sketch",
    "smooth", "soccer", "social", "socket", "softly", "source", "speech", "sphere", "spider", "spirit",
    "spoken", "spring", "square", "stable", "stairs", "steady", "stream", "street", "strict", "strike",
    "string", "strong", "studio", "submit", "subtle", "sudden", "summer", "supply", "switch", "symbol",
    "system", "tablet", "talent", "target", "temple", "tender", "thanks", "theory", "thread", "thrive",
    "ticket", "timber", "tissue", "tongue", "toward", "travel", "treaty", "trophy", "tunnel", "twenty",
    "unique", "united", "unless", "update", "upload", "urgent", "useful", "valley", "vector", "velvet",
    "vendor", "verify", "vessel", "victor", "violet", "vision", "visual", "volume", "voyage", "wander",
    "warmth", "wealth", "weapon", "weekly", "weight", "whilst", "window", "winner", "winter", "wisdom",
    "within", "wonder", "wooden", "worker", "worthy", "writer", "yellow", "yogurt", "zephyr", "zigzag",
    "zipper", "zodiac", "zombie",
]

ENG_CAPS = [
    # Every uppercase A-Z appears >= 2 times across real words
    "Apple", "April", "Brave", "Bright", "Cloud", "Crown", "Dream", "Drive",
    "Eagle", "Earth", "Flame", "Focus", "Giant", "Grace", "Happy", "Hello",
    "India", "Ithaca", "Judge", "Juice", "Karma", "Knight", "Light", "Lucky",
    "Magic", "Music", "Night", "North", "Ocean", "Olive", "Paper", "PenGPT",
    "Queen", "Quick", "River", "Royal", "Smart", "Smile", "Tiger", "Train",
    "Ultra", "Union", "Value", "Voice", "Water", "World", "Xavier", "Xenon",
    "Young", "Youth", "Zebra", "Zero", "Sam", "Harsh", "GitHub", "Python",
]

ENG_NUMS_PUNCT = [
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "10", "24", "35", "46", "57", "68", "79", "80", "91", "2026",
    "1947", "1184", "3.14", "0.5", "420!", "100%", "hello,", "world.", "yes?", "wow!",
    "don't", "it's", "we'll", "well-done", "(ok)", "note:", "a/b", "Q&A",
]


def build_english():
    seen = set()
    out = []
    for w in ENG_CALIBRATION + ENG_LOWER + ENG_CAPS + ENG_NUMS_PUNCT:
        if w not in seen and len(w.split()) == 1:
            seen.add(w)
            out.append(w)
    return out


# 2. HINDI WORDBANK (~550-600 words covering vowels, consonants, matras, conjuncts, digits, punct)
HI_CALIBRATION = [
    "कमल", "घर", "जल", "मन", "नल", "फल", "रथ", "सब", "हम", "कल",
    "राम", "नाम", "काम", "गम", "धन", "तन", "वन", "जग", "चमचम", "गरम",
]

HI_REAL_WORDS = [
    # Independent vowels (अ..औ >= 2 each)
    "अब", "अगर", "अनार", "आम", "आज", "आकाश", "इस", "इन", "इमली", "ईख", "ईश्वर", "ईंट",
    "उस", "उन", "उत्तर", "ऊन", "ऊपर", "ऊर्जा", "ऋषि", "ऋतु", "ऋण", "एक", "एकता", "एड़ी",
    "ऐसा", "ऐनक", "ऐरावत", "ओस", "ओखली", "ओम", "और", "औरत", "औषधि",
    # Common everyday words with full matra variety (ा ि ी ु ू ृ े ै ो ौ ं ँ ः ्)
    "है", "हैं", "नहीं", "मैं", "तुम", "आप", "वह", "यह", "मेरा", "तेरा", "हमारा", "तुम्हारा",
    "क्या", "क्यों", "कैसे", "कहाँ", "यहाँ", "वहाँ", "अभी", "कभी", "सभी", "पानी", "किताब", "दिल",
    "नीला", "पीला", "काला", "हरा", "लाल", "फूल", "सूरज", "चाँद", "तारा", "धरती", "हवा", "आग",
    "पेड़", "पत्ता", "नदी", "पहाड़", "समुद्र", "गाँव", "शहर", "देश", "भारत", "हिन्दी", "भाषा", "लिखना",
    "पढ़ना", "बोलना", "सुनना", "देखना", "सोचना", "समझना", "चलना", "दौड़ना", "हँसना", "रोना", "खाना", "पीना",
    "सोना", "जागना", "सुबह", "शाम", "रात", "दोपहर", "दिन", "सप्ताह", "महीना", "साल", "समय", "घड़ी",
    "पैसा", "रुपया", "बाजार", "दुकान", "स्कूल", "कॉलेज", "पुस्तक", "कलम", "कागज", "मेज", "कुर्सी", "दरवाजा",
    "खिड़की", "छत", "दीवार", "कमरा", "रसोई", "भोजन", "रोटी", "दाल", "चावल", "दूध", "दही", "चाय",
    "मीठा", "नमकीन", "खट्टा", "तीखा", "ठंड", "गर्मी", "बारिश", "धूप", "छाया", "बादल", "बिजली", "आँधी",
    "भाई", "बहन", "माता", "पिता", "दादा", "दादी", "नाना", "नानी", "चाचा", "मामा", "दोस्त", "मित्र",
    "प्रेम", "स्नेह", "खुशी", "दुःख", "अतः", "प्रातः", "पुनः", "निःसंदेह", "कृपा", "गृह", "वृक्ष", "पृथ्वी",
    "मृग", "दृश्य", "भृगु", "सृष्टि", "हृदय", "तृतया", "कृषि", "अमृत", "मातृ", "पितृ", "घृणा", "नृत्य",
    "खेल", "झील", "टमाटर", "डगर", "ढक्कन", "सड़क", "पढ़ाई", "चढ़ाई", "बूढ़ा", "गुड़िया", "लड़का", "लड़की",
    "याद", "शांति", "शक्ति", "भक्ति", "मुक्ति", "सत्य", "धर्म", "कर्म", "मर्म", "तर्क", "पर्व", "हर्ष",
    "वर्ष", "सूर्य", "चन्द्र", "इन्द्र", "नमस्ते", "स्वागत", "धन्यवाद", "शुभ", "लाभ", "जीवन", "सपना", "आशा",
    "क्षमा", "कक्षा", "परीक्षा", "शिक्षा", "रक्षा", "पत्र", "चित्र", "क्षेत्र", "नेत्र", "रात्रि", "यात्रा", "मित्रता",
    "ज्ञान", "विज्ञान", "अज्ञान", "संज्ञान", "श्रम", "श्रीमान", "श्रेष्ठ", "श्रवण", "प्रयास", "प्रथम", "प्रकाश", "प्रकार",
    "क्रम", "चक्र", "विक्रम", "ग्राम", "ग्रह", "संग्रह", "ब्रज", "ब्रह्म", "बाह्य", "साहस", "विश्वास", "प्रवास",
    "स्थान", "स्थित", "पुस्तक", "मस्त", "व्यस्त", "स्मरण", "विस्मय", "अन्त", "आनंद", "सुन्दर", "मन्दिर", "बन्दर",
    "अम्बर", "कम्पन", "दिल्ली", "बिल्ली", "बच्चा", "सच्चा", "सज्जन", "लज्जा", "पट्टा", "छुट्टी", "गड्ढा", "लड्डू",
    "उद्देश्य", "विद्या", "विद्वान", "द्वार", "द्वीप", "वाङ्मय", "पञ्चम", "चञ्चल", "गङ्गा", "सङ्गम",
    "कौन", "कौवा", "नौका", "मौसम", "चौराहा", "दौड़", "पौधा", "गौशाला", "तौलिया", "सौभाग्य", "औजार", "चौदह",
    "केला", "मेला", "ठेला", "खेत", "रेत", "चेहरा", "सेहत", "मेहनत", "बेहतर", "तेज", "जेब", "सेब",
    "थैला", "मैला", "पैदल", "भैया", "सैर", "बैठक", "कैमरा", "तैराक", "सैनिक", "दैनिक", "जैसा", "वैसा",
    "घोड़ा", "तोता", "मोर", "शोर", "चोर", "जोर", "डोर", "कोयल", "रोशन", "सोच", "लोक", "योग",
    "जंगल", "मंगल", "पतंग", "रंग", "तरंग", "शंख", "पंख", "हंस", "कंस", "चंचल", "घंटा", "झंडा",
    "आँख", "पाँव", "दाँत", "साँप", "बाँस", "काँच", "जाँच", "पाँच", "माँग", "छाँव", "हँसी", "फँसना",
    "तुझको", "मुझको", "उनको", "इनको", "चूहा", "जूता", "फूलदान", "कूड़ा", "झूला", "भूल", "धूल", "मूल",
    "गुलाब", "जुगनू", "सुमन", "कुसुम", "बुखार", "सुधार", "मधु", "साधु", "गुरु", "शुरु", "चतुर", "मधुर",
    "झंडा", "झरना", "झूठ", "झोपड़ी", "ठठेरा", "ठग", "ठीक", "ठोकर", "डमरू", "डाकिया", "डाली", "ढोल",
    "ढाल", "ढंग", "ढाई", "णमो", "कण", "गण", "रण", "क्षण", "प्राण", "त्रिकोण", "बाण", "वीणा",
    "कथा", "थाली", "थकान", "थोड़ा", "थल", "दवा", "दावा", "धनुष", "धारा", "धीरज", "धोखा", "फलदार",
    "फसल", "फैसला", "फुर्ती", "बगीचा", "बचपन", "भवन", "भालू", "भीड़", "भूख", "भेंट", "भोर", "भौरा",
    "यज्ञ", "यमुना", "योगी", "योजना", "षटकोण", "विषय", "भाषा", "आकर्षक", "उषा", "ऋषभ", "पोषण", "शोषण",
    "संवाद", "संस्कृति", "संसार", "संविधान", "संगीत", "संभव", "संकल्प", "अधिकार", "अभ्यास", "उपहार", "उदाहरण",
]

HI_DIGITS_PUNCT = [
    "०", "१", "२", "३", "४", "५", "६", "७", "८", "९",
    "१०", "२३", "४५", "६७", "८९", "२०२६", "१९४७", "०८", "१५", "३४",
    "है।", "था।", "हूँ।", "नहीं,", "हाँ,", "क्यों?", "कैसे?", "वाह!", "शाबाश!", "अरे!",
]


def extract_hi_pairs(word):
    consonants = set("कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसहड़ढ़")
    matras = set("ािीुूृेैोौृंँः")
    pairs = []
    i = 0
    while i < len(word):
        ch = word[i]
        if ch in consonants:
            if i + 1 < len(word) and word[i + 1] in matras:
                pairs.append((ch, word[i + 1]))
                i += 2
            else:
                pairs.append((ch, ""))
                i += 1
        else:
            i += 1
    return pairs


def build_hindi():
    seen = set()
    out = []
    for w in HI_CALIBRATION + HI_REAL_WORDS + HI_DIGITS_PUNCT:
        if w not in seen and len(w.split()) == 1:
            seen.add(w)
            out.append(w)

    # Top up any (consonant, matra) pair that appears < 2 times using compact 2-akshara words
    # Cover standard 33 consonants x 11 main matras ("" and ा ि ी ु ू े ै ो ौ ं)
    core_c = list("कखगघचछजझटठडढणतथदधनपफबभमयरलवशषसह")
    core_m = ["", "ा", "ि", "ी", "ु", "ू", "े", "ै", "ो", "ौ", "ं"]
    pair_counts = Counter()
    for w in out:
        for p in extract_hi_pairs(w):
            pair_counts[p] += 1

    needed = []
    for c in core_c:
        for m in core_m:
            shortfall = 2 - pair_counts[(c, m)]
            for _ in range(max(0, shortfall)):
                needed.append(c + m)

    rng = random.Random(42)
    rng.shuffle(needed)
    fillers = ["क", "म", "न", "ल", "र", "त", "स", "प"]
    i = 0
    while i < len(needed):
        a = needed[i]
        b = needed[i + 1] if i + 1 < len(needed) else rng.choice(fillers)
        w = a + b
        if w not in seen:
            seen.add(w)
            out.append(w)
            i += 2
        else:
            w2 = a + rng.choice(fillers)
            if w2 not in seen:
                seen.add(w2)
                out.append(w2)
            i += 1
    return out


def audit(eng, hi):
    ec = Counter("".join(eng))
    missing_lower = [c for c in "abcdefghijklmnopqrstuvwxyz" if ec[c] < 2]
    missing_upper = [c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if ec[c] < 2]
    missing_digit = [c for c in "0123456789" if ec[c] < 2]
    print(f"English words: {len(eng)}")
    print(f"  min lower count: {min(ec[c] for c in 'abcdefghijklmnopqrstuvwxyz')}, missing<2: {missing_lower}")
    print(f"  min upper count: {min(ec[c] for c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ')}, missing<2: {missing_upper}")
    print(f"  min digit count: {min(ec[c] for c in '0123456789')}, missing<2: {missing_digit}")

    hc = Counter("".join(hi))
    vowels = "अआइईउऊऋएऐओऔ"
    cons = "कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसहड़ढ़"
    matras = "ािीुूृेैोौ्ंँः"
    hi_digits = "०१२३४५६७८९"
    pc = Counter(p for w in hi for p in extract_hi_pairs(w))
    core_c = "कखगघचछजझटठडढणतथदधनपफबभमयरलवशषसह"
    core_m = ["", "ा", "ि", "ी", "ु", "ू", "े", "ै", "ो", "ौ", "ं"]
    low_pairs = [(c + m, pc[(c, m)]) for c in core_c for m in core_m if pc[(c, m)] < 2]
    print(f"Hindi words: {len(hi)}")
    print(f"  min vowel count: {min(hc[c] for c in vowels)}, <2: {[c for c in vowels if hc[c] < 2]}")
    print(f"  min consonant count: {min(hc[c] for c in cons)}, <2: {[c for c in cons if hc[c] < 2]}")
    print(f"  min matra count: {min(hc[c] for c in matras)}, <2: {[c for c in matras if hc[c] < 2]}")
    print(f"  min Hindi digit count: {min(hc[c] for c in hi_digits)}, <2: {[c for c in hi_digits if hc[c] < 2]}")
    print(f"  (consonant x matra) pairs < 2: {len(low_pairs)} {low_pairs[:10]}")


def main():
    eng = build_english()
    hi = build_hindi()
    audit(eng, hi)
    os.makedirs("collector", exist_ok=True)
    js = (
        "// Auto-generated by tools/build_wordbanks.py\n"
        f"window.WORDBANKS = {{\n"
        f"  english: {json.dumps(eng, ensure_ascii=False)},\n"
        f"  hindi: {json.dumps(hi, ensure_ascii=False)}\n"
        f"}};\n"
    )
    out_path = os.path.join("collector", "wordbanks.js")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(js)
    print(f"Wrote {out_path} ({len(eng)} English + {len(hi)} Hindi = {len(eng) + len(hi)} total)")


if __name__ == "__main__":
    main()
