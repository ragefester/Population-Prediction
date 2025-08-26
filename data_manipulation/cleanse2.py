# import necessary libraries
import pandas as pd


# import csv file
df2 = pd.read_csv(r'path\to\data_files\world_population_data2.csv')
'''First Look at data'''
# We now want to look at the data
#print(df2.head())
#print(df2.info)

'''Keep only relevant columns'''
# we can see from this that the dataframe has 17 columns. We are interested in only 9
df2 = df2.drop(['Rank', 'Capital', 'Continent', 'Area (km²)', 'Density (per km²)', 'Growth Rate', 'World Population Percentage'], axis=1)#for dropping columns

#print(df2.head())
#print(df2.info)
# now we only have the 9 columns wanted for this project

from sklearn.preprocessing import LabelEncoder
labelencoder = LabelEncoder()

df2['CCA3'] = labelencoder.fit_transform(df2['CCA3'])
#print(df2.head())

df2 = df2.rename(columns={'2022 Population': '2022', '2020 Population': '2020', '2015 Population': '2015', '2010 Population': '2010', '2000 Population': '2000', '1990 Population': '1990', '1980 Population': '1980', '1970 Population': '1970', 'Country/Territory': 'country', 'CCA3': 'cca3'})

df2.to_csv(r"path\to\data_files\cleansed_data2.csv", index=False)
