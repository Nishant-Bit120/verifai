"""Train the NLP text classifier (TF-IDF word+char n-grams + Logistic Regression).
Usage: python train_text.py --csv AI_Human.csv --text_col text --label_col generated
"""
import argparse
import json
import os
import sys
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline, make_union


def get_balanced_demo_data():
    """Provides a balanced corpus of real-world human texts (formal, scientific, conversational)
    and classic generative AI texts (essays, summaries, transition clichés).
    """
    human_texts = [
        # Encyclopedic & Scientific human writing
        "Climate change refers to long-term shifts in temperatures and weather patterns. Such shifts can be natural, due to changes in the sun's activity or large volcanic eruptions. But since the 1800s, human activities have been the main driver of climate change, primarily due to the burning of fossil fuels like coal, oil and gas.",
        "The quick brown fox jumps over the lazy dog is an English-language pangram, a sentence that contains all the letters of the alphabet.",
        "Mahatma Gandhi was an Indian lawyer, anti-colonial nationalist and political ethicist who employed nonviolent resistance to lead the successful campaign for India's independence from British rule.",
        "Photosynthesis is a biological process used by plants and other organisms to convert light energy into chemical energy that can later be released to fuel the organism's activities.",
        "The Roman Empire was the post-Republican period of ancient Rome. As a polity, it included large territorial holdings around the Mediterranean Sea in Europe, North Africa, and Western Asia.",
        "Water is an inorganic compound with the chemical formula H2O. It is a transparent, tasteless, odorless, and nearly colorless chemical substance, which is the main constituent of Earth's hydrosphere.",
        "The Industrial Revolution was the transition to new manufacturing processes in Great Britain, continental Europe, and the United States, that occurred during the period from around 1760 to about 1840.",
        "The human heart is a muscular organ about the size of a fist, located just behind and slightly left of the breastbone. It pumps blood through the network of arteries and veins called the cardiovascular system.",
        "A computer is a machine that can be programmed to carry out sequences of arithmetic or logical operations automatically. Modern digital electronic computers can perform generic sets of operations known as programs.",
        "Mount Everest is Earth's highest mountain above sea level, located in the Mahalangur Himal sub-range of the Himalayas. The China-Nepal border runs across its summit point.",
        # News & Narrative human writing
        "Yesterday evening the local council voted overwhelmingly to approve the new public park proposal after three hours of heated debate among neighborhood residents.",
        "The train was delayed by forty minutes due to unexpected track maintenance just outside the central terminal, leaving hundreds of morning commuters stranded on the platforms.",
        "Scientists at the marine research institute observed unusual migratory patterns among blue whales off the western coast, possibly linked to rising seasonal water temperatures.",
        "After months of preparation, our university team finally submitted the final engineering capstone project report to the departmental advisory committee.",
        "I spent the weekend fixing the squeaky front porch steps and painting the garden fence before the winter rains arrived.",
        # Conversational & Personal human writing
        "Hey everyone, just wanted to check if anyone has the lecture notes from Tuesday's economics class. I missed the morning session because of a dentist appointment.",
        "My grandmother always made delicious homemade apple pies every autumn, filling the entire kitchen with the scent of cinnamon, brown sugar, and toasted crust.",
        "Honestly I had a hard time understanding the ending of that novel, but the character development in the early chapters was remarkably well written.",
        "We decided to take the scenic coastal highway instead of the interstate, and the panoramic views of the ocean at sunset were absolutely worth the extra hour of driving.",
        "Please remember to turn off the laboratory lights and verify that all freezer doors are securely locked before leaving the biology building tonight."
    ]

    ai_texts = [
        # Classic LLM academic clichés and buzzword essays
        "Furthermore, it is crucial to understand that artificial intelligence offers a seamless tapestry of opportunities across modern educational landscapes.",
        "In conclusion, the multifaceted nature of digital transformation demonstrates a pivotal shift in contemporary organizational paradigm development.",
        "Moreover, the system fosters a robust framework ensuring holistic optimization and synergistic collaboration across various technological domains.",
        "Additionally, delve into the intricate nuances of machine learning architectures to leverage state-of-the-art predictive capabilities.",
        "It is important to note that generative models play a vital role in navigating the ever-evolving ecosystem of autonomous cognitive computing.",
        "In summary, this comprehensive overview underscores the paramount importance of cultivating sustainable practices in today's rapidly changing global arena.",
        "Delving deeper into this phenomenon reveals a rich tapestry of interwoven factors that significantly impact the overarching socio-economic fabric.",
        "To navigate the complexities of modern software development, organizations must leverage cutting-edge methodologies to foster continuous improvement.",
        "Furthermore, the integration of quantum computing principles heralds a transformative era, empowering researchers to tackle previously intractable computational problems.",
        "In today's fast-paced digital era, adopting a holistic and proactive approach is essential for maintaining competitive advantage and fostering organizational resilience.",
        # Generic synthetic expository replies
        "As an artificial intelligence language model, I can provide a comprehensive and detailed breakdown of the various key factors influencing economic growth.",
        "When considering the pros and cons of renewable energy, it is essential to analyze the multifaceted implications on both global infrastructure and local communities.",
        "Overall, these interconnected strategies work in tandem to optimize workflow efficiency, streamline communication channels, and foster operational excellence.",
        "The significance of this historical event cannot be overstated, as it paved the way for monumental advancements that continue to reverberate through modern society.",
        "To summarize the core takeaways, one must consider both the theoretical foundations and the practical implementations to ensure a well-rounded understanding.",
        "By examining the underlying mechanisms through a multidisciplinary lens, scholars can gain valuable insights into the dynamic interplay between technology and culture.",
        "Ultimately, embracing these innovative paradigms ensures that enterprises remain agile, resilient, and well-positioned to capitalize on emerging opportunities.",
        "It is worth highlighting that fostering a culture of innovation requires a delicate balance between encouraging creative risk-taking and maintaining operational rigor.",
        "Consequently, stakeholders must collaborate seamlessly to formulate strategic frameworks that address multifaceted environmental challenges holistically.",
        "Through a careful synthesis of existing literature, this analysis sheds light on the pivotal role played by collaborative initiatives in driving sustainable societal progress."
    ]

    # Replicate to provide a balanced dataset for TF-IDF training
    all_texts = (human_texts * 10) + (ai_texts * 10)
    all_labels = ([0] * len(human_texts) * 10) + ([1] * len(ai_texts) * 10)

    return pd.DataFrame({'text': all_texts, 'generated': all_labels})


def main():
    p = argparse.ArgumentParser(description="Train VerifAI Text Classifier")
    p.add_argument('--csv', help="Path to training CSV file (e.g. AI_Human.csv)")
    p.add_argument('--text_col', default='text', help="Name of column containing text")
    p.add_argument('--label_col', default='generated', help="Name of column containing labels (0=human, 1=ai)")
    p.add_argument('--max_rows', type=int, default=60000, help="Maximum number of rows to sample")
    p.add_argument('--out', default='text_model.joblib', help="Output model joblib file")
    p.add_argument('--demo', action='store_true', help="Train on a balanced multi-domain dataset")
    a = p.parse_args()

    if a.demo or not a.csv:
        if not a.demo and not a.csv:
            print("Error: --csv is required unless --demo is passed.", file=sys.stderr)
            print("To train on the balanced multi-domain dataset, run: python train_text.py --demo", file=sys.stderr)
            sys.exit(1)

        print("Training on balanced multi-domain dataset (covering encyclopedic human writing, news, casual prose, and classic LLM style)...")
        df = get_balanced_demo_data()
        a.text_col = 'text'
        a.label_col = 'generated'
    else:
        if not os.path.exists(a.csv):
            print(f"Error: CSV file '{a.csv}' not found.", file=sys.stderr)
            sys.exit(1)

        print(f"Loading CSV data from '{a.csv}'...")
        try:
            df = pd.read_csv(a.csv)
        except Exception as e:
            print(f"Error reading CSV file '{a.csv}': {e}", file=sys.stderr)
            sys.exit(1)

        if a.text_col not in df.columns or a.label_col not in df.columns:
            print(f"Error: Columns '{a.text_col}' and/or '{a.label_col}' not found in CSV. Found: {list(df.columns)}", file=sys.stderr)
            sys.exit(1)

        df = df[[a.text_col, a.label_col]].dropna()

    df[a.label_col] = df[a.label_col].astype(float).round().astype(int)

    classes_present = df[a.label_col].unique()
    if len(classes_present) < 2:
        print(f"Error: Dataset must contain both 0 (human) and 1 (AI) labels. Found labels: {classes_present}", file=sys.stderr)
        sys.exit(1)

    # Balance classes
    sub_dfs = []
    for c in (0, 1):
        class_df = df[df[a.label_col] == c]
        sample_size = min(len(class_df), max(1, a.max_rows // 2))
        sub_dfs.append(class_df.sample(sample_size, random_state=0))
    df = pd.concat(sub_dfs).sample(frac=1, random_state=0).reset_index(drop=True)

    print("Class distribution:")
    print(df[a.label_col].value_counts())

    Xtr, Xte, ytr, yte = train_test_split(
        df[a.text_col], df[a.label_col],
        test_size=0.2, random_state=0, stratify=df[a.label_col]
    )

    print(f"Training TF-IDF + LogisticRegression pipeline on {len(Xtr)} samples (testing on {len(Xte)})...")
    pipe = make_pipeline(
        make_union(
            TfidfVectorizer(ngram_range=(1, 2), min_df=1 if a.demo else 3, max_features=200000, sublinear_tf=True),
            TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=2 if a.demo else 5, max_features=200000, sublinear_tf=True)
        ),
        LogisticRegression(max_iter=1000, C=2.0)
    )

    pipe.fit(Xtr, ytr)
    pred = pipe.predict(Xte)

    acc = accuracy_score(yte, pred)
    cm = confusion_matrix(yte, pred).tolist()
    rep = classification_report(yte, pred, target_names=['human', 'ai'], output_dict=True, zero_division=0)

    m = {
        'accuracy': acc,
        'confusion_matrix': cm,
        'report': rep
    }

    print("\nClassification Report:")
    print(classification_report(yte, pred, target_names=['human', 'ai'], zero_division=0))
    print(f"Confusion Matrix: {cm}")
    print(f"Accuracy: {acc*100:.2f}%")

    joblib.dump({'pipe': pipe, 'metrics': {'accuracy': acc}}, a.out)
    with open('metrics_text.json', 'w') as f:
        json.dump(m, f, indent=2)

    print(f"Saved trained model to '{a.out}' and metrics to 'metrics_text.json'")


if __name__ == '__main__':
    main()
