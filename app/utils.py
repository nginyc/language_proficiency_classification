import pandas as pd
import evaluate
import torch
import random
import numpy as np
from IPython.display import display
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score
import matplotlib.pyplot as plt
from tqdm import tqdm

SEED = 42
CEFR_LEVELS = ['A1', 'A2', 'B1', 'B2', 'C1']


_accuracy_eval = evaluate.load("accuracy")
_f1_eval = evaluate.load("f1")

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def load_train_dataset(size=None, seed=SEED, even_classes=False):
    df_texts_train = pd.read_csv('./data/texts_train.csv')

    size = size or len(df_texts_train)

    if even_classes:
        num_samples_per_class = size // len(CEFR_LEVELS) 
        
        dfs = []
        leftover = size
        for (i, level) in enumerate(CEFR_LEVELS):
            df_level = df_texts_train[df_texts_train['cefr'] == level]
            if len(df_level) < num_samples_per_class:
                raise ValueError(f"Not enough samples for level {level}. Required: {num_samples_per_class}, Available: {len(df_level)}")
            
            df = df_level.sample(min(num_samples_per_class, leftover), random_state=seed)
            dfs.append(df)
            leftover -= len(df)
        
        return pd.concat(dfs, ignore_index=True)        
    else:
        return df_texts_train.sample(size, random_state=seed) if size < len(df_texts_train) else df_texts_train

def load_test_datasets(size=None, seed=SEED):
    df_texts_test_stratified = pd.read_csv('./data/texts_test_stratified.csv')
    df_texts_test_seen = pd.read_csv('./data/texts_test_seen.csv')
    df_texts_test = pd.read_csv('./data/texts_test.csv')

    if size is not None:
        df_texts_test_stratified = df_texts_test_stratified.sample(size, random_state=seed)
        df_texts_test_seen = df_texts_test_seen.sample(size, random_state=seed)
        df_texts_test = df_texts_test.sample(size, random_state=seed)

    return (df_texts_test_stratified, df_texts_test_seen, df_texts_test)

def analyze_predictions(logits, df_texts, num_top_misclassifications=0):
    labels = df_texts['cefr'].apply(lambda y: CEFR_LEVELS.index(y))

    preds = np.argmax(logits, axis=1)
    _f1_eval.compute(predictions=preds, references=labels, average='macro')

    accuracy = (_accuracy_eval.compute(predictions=preds, references=labels) or {}).get('accuracy')
    print(f'Accuracy: {accuracy:.4f}')

    f1 = (_f1_eval.compute(predictions=preds, references=labels, average='macro') or {}).get('f1')
    print(f'F1 score (macro): {f1:.4f}')
    
    print('Confusion matrix:')
    display(confusion_matrix(labels, preds))

    print('Classification report:')
    print(classification_report(labels, preds, target_names=CEFR_LEVELS))

    if num_top_misclassifications > 0:
        print(f'Top misclassifications:')
        is_misclassified = (preds != labels)
        logits_misclassified = torch.from_numpy(logits[is_misclassified])
        probs = torch.softmax(logits_misclassified, dim=1).numpy()
        df_texts_misclassified = df_texts[is_misclassified].copy()
        df_texts_misclassified['cefr_prob'] = probs[np.arange(len(probs)), labels[is_misclassified]]
        df_texts_misclassified[[f'{x}_prob' for x in CEFR_LEVELS]] = probs
        
        with pd.option_context('display.max_colwidth', None):
            display(df_texts_misclassified.sort_values(by='cefr_prob', ascending=True).head(num_top_misclassifications))

def compute_training_metrics(eval_pred):
    (preds, labels) = eval_pred
    preds = np.argmax(preds, axis=1)
    return {
        'accuracy': (_accuracy_eval.compute(predictions=preds, references=labels) or {}).get('accuracy'),
        'f1': (_f1_eval.compute(predictions=preds, references=labels, average='macro') or {}).get('f1')
    }

def get_cefr_level(level: int):
    '''
    For a given "level" (Englishtown level), get the corresponding CEFR language proficiency level.
    '''
    if 1 <= level <= 3:
        return 'A1'
    elif 4 <= level <= 6:
        return 'A2'
    elif 7 <= level <= 9:
        return 'B1'
    elif 10 <= level <= 12:
        return 'B2'
    elif 13 <= level <= 15:
        return 'C1'
    elif level == 16:
        return 'C2'
    
    raise Exception(f"Invalid level: {level}")

class PosTagEncoder:
    def __init__(self):
        self.vocab = { '<PAD>': 0 }

    def fit(self, pos_tags: list[list[str]]):
        for tags in pos_tags:
            for tag in tags:
                if tag not in self.vocab:
                    self.vocab[tag] = len(self.vocab)

        return self
    
    def transform(self, pos_tags: list[list[str]], max_len: int | None = None):
        return [
            [self.vocab.get(tag, self.vocab['<PAD>']) for tag in tags[:max_len]]
            for tags in pos_tags
        ]
    
def analyze_permutation_importance(
    df: pd.DataFrame, y_true, feature_names, predict, n_repeats=1
):
    y_pred = predict(df)
    base_score = f1_score(y_true, y_pred, average='macro')

    importances = []
    for feature_name in tqdm(feature_names):
        drops = []
        for _ in range(n_repeats):
            y_pred_perm = predict(df.assign(**{
                feature_name: df[feature_name].sample(frac=1, random_state=42).values
            }))
            perm_score = f1_score(y_true, y_pred_perm, average='macro')
            drops.append(base_score - perm_score)
            print(perm_score, base_score, feature_name)

        importances.append(np.mean(drops))

    sorted_imp = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)
    features = [f for f, _ in sorted_imp]
    scores = [s for _, s in sorted_imp]

    norm = mcolors.Normalize(vmin=min(scores), vmax=max(scores))
    cmap = cm.get_cmap('viridis')
    colors = [cmap(norm(s)) for s in scores]

    plt.figure(figsize=(10, 6))
    plt.barh(features[::-1], scores[::-1], color=colors[::-1])
    plt.xlabel("F1 Drop When Shuffled")
    plt.title("Permutation Importance")
    plt.tight_layout()
    plt.show()

    return dict(zip(feature_names, importances))
