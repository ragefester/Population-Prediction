import pandas as pd
a = pd.read_csv(r"path\to\data_files\cleansed_data1.csv")
b = pd.read_csv(r"path\to\data_files\cleansed_data2.csv")
b1 = b.drop(columns=['cca3', 'country'], axis=1)#for dropping columns
a1 = a.drop(columns=['cca3', 'country'], axis=1)
df = pd.concat([a1, b1])

df.to_csv(r"path\to\data_files\combined.csv", index=False)