from typing import Iterable
import spacy
import numpy as np
from scipy.stats import entropy
from collections import Counter, defaultdict
from spellchecker import SpellChecker
from wordfreq import zipf_frequency
from tqdm import tqdm

# Initialize tools
spell = SpellChecker()

# Discourse markers list (for cohesion)
DISCOURSE_MARKERS = set([
    "however", "therefore", "moreover", "in addition", "furthermore", "consequently", 
    "although", "though", "nevertheless", "nonetheless", "for example", "for instance"
])

try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    # Download the model if not present
    from spacy.cli.download import download
    download("en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")

def get_features(
    texts: Iterable[str],
    selected_features: Iterable[str] = (
        'pos_tags', 'avg_sent_len', 'noun_ratio', 'verb_ratio', 'pos_entropy', 'pos_diversity'
    )
):
    docs = nlp.pipe(texts, disable=["ner", "textcat"]) # Disable unused Spacy processing for speed

    features = defaultdict(list)
    for text, doc in tqdm(list(zip(texts, docs))):
        token_pos_tags = _get_universal_token_pos_tags(doc)
        token_pos_counts = Counter(token_pos_tags)

        for selected_feature in selected_features or []:
            features[selected_feature].append(({
                # POS tags
                'pos_tags': lambda: _get_language_pos_tags(doc),

                # Syntactic complexity
                'avg_sent_len': lambda: _get_avg_sent_len(doc),
                'subordination_ratio': lambda: _get_subordination_ratio(doc),
                'avg_dep_dist': lambda: _get_avg_dependency_distance(doc),
                'clause_complexity_ratio': lambda: _get_clause_complexity_ratio(doc),
                'verb_phrase_complexity': lambda: _get_verb_phrase_complexity(doc),
                'modal_verb_ratio': lambda: _get_modal_verb_ratio(doc),
                'noun_ratio': lambda: _get_ratio(token_pos_counts, "NOUN", len(token_pos_tags)),
                'verb_ratio': lambda: _get_ratio(token_pos_counts, "VERB", len(token_pos_tags)),

                # Lexical diversity
                'type_token_ratio': lambda: _get_type_token_ratio(doc),
                'pos_entropy': lambda: _get_pos_entropy(token_pos_tags, token_pos_counts),
                'pos_diversity': lambda: _get_pos_diversity(token_pos_tags, token_pos_counts),
                'rare_word_ratio': lambda: _get_rare_word_ratio(doc),
                'avg_word_length': lambda: _get_avg_word_length(doc),
                'lexical_sophistication_index': lambda: _get_lexical_sophistication(doc),
                'information_density': lambda: _get_information_density(doc),

                # Discourse coherence
                'connective_density': lambda: _get_connective_density(text),
                'cohesive_device_diversity': lambda: _get_cohesive_diversity(text),

                # Accuracy
                'num_spelling_errors': lambda: _count_spelling_errors(text),
            })[selected_feature]())

    return features

def _get_language_pos_tags(doc):
    return [t.tag_ for t in doc]

def _get_universal_token_pos_tags(doc):
    return [t.pos_ for t in doc if not t.is_punct and not t.is_space]

def _get_avg_sent_len(doc):
    sentences = list(doc.sents)
    if not sentences:
        return 0
    return np.mean([len(sent) for sent in sentences])

def _get_pos_entropy(pos_tags, pos_counts):
    total_tokens = len(pos_tags)
    if total_tokens == 0:
        return 0
    pos_probs = np.array(list(pos_counts.values())) / total_tokens
    return entropy(pos_probs, base=2)

def _get_pos_diversity(pos_tags, pos_counts):
    total_tokens = len(pos_tags)
    if total_tokens == 0:
        return 0
    return len(pos_counts) / total_tokens

def _get_ratio(pos_counts, tag, total):
    return pos_counts.get(tag, 0) / total if total else 0

def _get_subordination_ratio(doc):
    total_clauses = 0
    subords = 0
    for sent in doc.sents:
        for token in sent:
            if token.dep_ in ("mark", "advcl", "relcl", "csubj", "ccomp"):
                subords += 1
            if token.dep_ in ("ROOT", "advcl", "relcl"):
                total_clauses += 1
    return subords / total_clauses if total_clauses else 0

def _get_avg_dependency_distance(doc):
    dists = [abs(token.i - token.head.i) for token in doc if token.dep_ != "ROOT"]
    return np.mean(dists) if dists else 0

# Measures ratio of complex clauses (adverbial, relative, complement clauses) to total clauses. Syntactic complexity (clause complexity).
def _get_clause_complexity_ratio(doc):
    complex_clauses = 0
    total_clauses = 0
    for sent in doc.sents:
        root = [t for t in sent if t.dep_ == "ROOT"]
        if not root:
            continue
        total_clauses += 1
        complex_deps = {"advcl", "relcl", "ccomp"}
        if any(t.dep_ in complex_deps for t in root[0].subtree):
            complex_clauses += 1
    return complex_clauses / total_clauses if total_clauses else 0

# Detects use of auxiliaries, passive voice, and negation in verb phrases. Grammatical accuracy and complexity (verb phrases)
def _get_verb_phrase_complexity(doc):
    complex_count = 0
    total_verbs = 0
    for token in doc:
        if token.pos_ not in {"VERB", "AUX"}:
            continue
        total_verbs += 1
        # Check for auxiliary verbs or complex structures
        if any(c.dep_ in {"aux", "auxpass", "neg"} for c in token.children):
            complex_count += 1
    return complex_count / total_verbs if total_verbs else 0

def _get_modal_verb_ratio(doc):
    modals = {"can", "could", "may", "might", "shall", "should", "will", "would", "must"}
    modal_count = sum(1 for token in doc if token.text.lower() in modals and token.pos_ == "AUX")
    verb_count = sum(1 for token in doc if token.pos_ == "VERB" or token.pos_ == "AUX")
    return modal_count / verb_count if verb_count else 0

def _get_type_token_ratio(doc):
    tokens = [t.text.lower() for t in doc if not (t.is_punct or t.is_space)]
    types = set(tokens)
    return len(types) / len(tokens) if tokens else 0

def _get_rare_word_ratio(doc, threshold=4.0):
    words = [t.text.lower() for t in doc if t.is_alpha]
    rare_words = [w for w in words if zipf_frequency(w, "en") < threshold]
    return len(rare_words) / len(words) if words else 0

def _get_avg_word_length(doc):
    words = [t.text for t in doc if t.is_alpha]
    return np.mean([len(w) for w in words]) if words else 0

# Inverse Zipf frequency to quantify vocabulary sophistication. Lexical range and control (sophistication index)
def _get_lexical_sophistication(doc):
    content_words = [t for t in doc if t.pos_ in {"NOUN", "VERB", "ADJ", "ADV"}]
    if not content_words:
        return 0
    
    # Add epsilon to avoid division by zero
    epsilon = 1e-10
    sophistication_scores = [
        1 / (zipf_frequency(t.text.lower(), "en") + epsilon) 
        for t in content_words
    ]
    
    return np.mean(sophistication_scores)

# Ratio of content words (nouns/verbs/adjectives/adverbs) to total tokens. Propositional density (information density)
def _get_information_density(doc):
    content_words = [t for t in doc if t.pos_ in {"NOUN", "VERB", "ADJ", "ADV"}]
    total_tokens = len([t for t in doc if not t.is_punct and not t.is_space])
    return len(content_words) / total_tokens if total_tokens else 0

def _get_connective_density(text):
    words = text.lower().split()
    num_connectives = sum(1 for w in words if w in DISCOURSE_MARKERS)
    return num_connectives / len(words) if words else 0

# Measures variety of discourse markers used (unique/total ratio). Cohesion and coherence (device diversity)
def _get_cohesive_diversity(text):
    words = text.lower().split()
    markers = [w for w in words if w in DISCOURSE_MARKERS]
    if not markers:
        return 0
    diversity = len(set(markers)) / len(markers)
    return diversity

def _count_spelling_errors(text):
    words = text.split()
    misspelled = spell.unknown(words)
    return len(misspelled)
