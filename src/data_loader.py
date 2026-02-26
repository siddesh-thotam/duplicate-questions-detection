import pandas as pd

def load_data(path, sample_size=10000):
    df = pd.read_csv(path)
    df = df[['question1', 'question2', 'is_duplicate']]
    df.dropna(inplace=True)
    
    return df.sample(sample_size, random_state=42)