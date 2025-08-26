# import necessary libraries
import pandas as pd


# import csv file
df1 = pd.read_csv(r'path\to\data_files\world_population_data1.csv')
'''First Look at data'''
# We now want to look at the data
#print(df1.head())
#print(df1.info)

'''Keep only relevant columns'''
# we can see from this that the dataframe has 17 columns. We are interested in only 9
df1 = df1.drop(['rank', 'continent', '2023 population', 'area (km²)', 'density (km²)', 'growth rate', 'world percentage'], axis=1)#for dropping columns
#print(df1.head())
#print(df1.info)
# now we only have the 9 columns wanted for this project

'''Deal with Categorical Data'''
# Right now we still have one column, cca3 which is of type object
# This is gonna be our identifying key as we know for sure the cca3 for all countries is consistent throughout data-sources

from sklearn.preprocessing import LabelEncoder
labelencoder = LabelEncoder()

df1['cca3'] = labelencoder.fit_transform(df1['cca3'])
#print(df1.head())

'''Change Heading names'''
# I'm changing the headings to make referencing consistent and easier later
df1 = df1.rename(columns={'2022 population': '2022', '2020 population': '2020', '2015 population': '2015', '2010 population': '2010', '2000 population': '2000', '1990 population': '1990', '1980 population': '1980', '1970 population': '1970'})
#print(df1.head())

df1.to_csv(r"path\to\data_files\cleansed_data1.csv", index=False)