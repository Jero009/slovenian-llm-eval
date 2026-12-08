def doc_to_text(doc):
    answer_to_num = {"1": 0, "2": 1}
    return answer_to_num[doc["answer"]]


def doc_to_target(doc):
    idx = doc["sentence"].index("_") + 1
    return doc["sentence"][idx:].strip()


def doc_to_choice(doc):
    idx = doc["sentence"].index("_")
    options = [doc["option1"], doc["option2"]]
    return [doc["sentence"][:idx] + opt for opt in options]


def doc_to_text_gen(doc):
    return (
        "Izberi pravilen nadaljevek in odgovori SAMO s črko.\n\n"
        + doc["sentence"]
        + "\nA) "
        + doc["option1"]
        + "\nB) "
        + doc["option2"]
        + "\nOdgovor:"
    )


def doc_to_target_gen(doc):
    answer_to_num = {"1": 0, "2": 1}
    return "AB"[answer_to_num[doc["answer"]]]
