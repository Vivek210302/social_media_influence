import pandas as pd
import os

file_path = "D:\\data_science_project\\social_media_influence\\Impacto dos Algoritmos das Redes Sociais no Comportamento de Consumo em Rondon do Pará (1).csv"

try:
    df = pd.read_csv(file_path)
    print("Columns:", df.columns.tolist())
    for col in df.columns:
        print(f"\nUnique values in '{col}':")
        print(df[col].unique())
except Exception as e:
    print(f"Error: {e}")

