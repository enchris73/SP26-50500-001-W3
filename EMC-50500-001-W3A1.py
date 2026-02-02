# --------------------------- #
# Elijah Christy              #
# 2026-1-30                   #
# Purdue University           #
# Foundations in Data Science #
# Week 3 Assignment 1         #
# --------------------------- #

## Import modules

## Loading the Iris dataset from sklearn
from sklearn import datasets
iris = datasets.load_iris()

## Importing data science tools
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

## Creating the PlantGrowth dataframe provided in Brightspace
data = { "weight": [4.17, 5.58, 5.18, 6.11, 4.50, 4.61, 5.17, 4.53, 5.33, 5.14, 4.81, 4.17, 4.41, 3.59, 5.87, 3.83, 6.03, 4.89, 4.32, 4.69, 6.31, 5.12, 5.54, 5.50, 5.37, 5.29, 4.92, 6.15, 5.80, 5.26], "group": ["ctrl"] * 10 + ["trt1"] * 10 + ["trt2"] * 10}
PlantGrowth = pd.DataFrame(data)

## ----------- ##
## Question 1a ##
## ----------- ##

## Create the histogram as shown in the course video

## Initital attempt in matplotlib
#plt.hist(data['weight'], bins=20, color='skyblue', edgecolor='black')

## I prefer the seaborn version for the density curve
sns.histplot(data['weight'], bins=20, kde=True, color='skyblue', edgecolor='black')

## Add titles and labels
plt.title('Plant Growth (weight)')
plt.xlabel('Weight')
plt.ylabel('Frequency')

## Show the plot
plt.show()

## ----------- ##
## Question 1b ##
## ----------- ##

## The peak of the density curve is shifted to the right of the graph,
## so I would expect the median to be higher than the mean.

## ----------- ##
## Question 1c ##
## ----------- ##

## Use numpy to calculate the mean and median
mean = np.mean(data['weight'])
median = np.median(data['weight'])

## Extra examples included from video for curiosity
# std_dev = np.std(data['weight'])
# variance = np.var(data['weight'])
# quantiles = np.percentile(data['weight'], [25, 50, 75])
# iqr = np.percentile(data['weight'], 75) - np.percentile(data['weight'], 25)

## Show the results
print(f"Mean: {mean}")
print(f"Median: {median}")

## Output for the extra metrics above
# print(f"Standard Deviation: {std_dev}")
# print(f"Variance: {variance}")
# print(f"Quantiles: {quantiles}")
# print(f"Interquartile Range (IQR): {iqr}")

## ----------- ##
## Question 1d ##
## ----------- ##

## We want to know what measurement is the cutoff for the top 27%,
## so we find the result by storing the bottom 73% of Sepal.Width values.
top_27 = np.percentile(data['weight'], [73])

## Show the result with the same format as the question
print(f"Only 27% of the flowers have a Sepal.Width higher than {top_27[0]} cm.")

## ----------- ##
## Question 1e ##
## ----------- ##

## Loading the dataset into seaborn and creating a pairplot
sb_iris = sns.load_dataset('iris')
sns.pairplot(sb_iris, hue='species', markers='o')

# Show the plot
plt.show()

## ----------- ##
## Question 1f ##
## ----------- ##

## Based on the plot pairs, petal length and petal width seem to have the strongest relationship.
## Conversely, sepal length and sepal width appear to have the weakest relationship.

## ----------- ##
## Question 2a ##
## ----------- ##

## Finding the boundaries of the bins.
## The maximum and minimum values should both be included.
## 3.3 was given to us as the minimum boundary, which includes the lowest value: 3.49
## 6.6 is an increment of 0.3 and would include the maximum value: 6.31
max_weight = np.max(data['weight'])
min_weight = np.min(data['weight'])

print(max_weight) # 6.31
print(min_weight) # 3.49

weight_bins = np.arange(3.3, 6.6, 0.3)

## Creating the histogram
plt.figure(figsize=(10, 6))
plt.hist(PlantGrowth['weight'], bins=weight_bins, edgecolor='black', color='skyblue')

## Apparently matplotlib has an xticks function that can align the bins.
## For the purpose of this question, it definitely improves reabability.
plt.xticks(weight_bins)

## Add titles and labels
plt.title('Plant Growth (weight with breakpoints)')
plt.xlabel('Weight')
plt.ylabel('Frequency')
plt.show()
## TODO: uncomment before submission

## ----------- ##
## Question 2b ##
## ----------- ##

## Creating the boxplot
sns.boxplot(data=PlantGrowth, x='group', y='weight', palette='Set1')

## Add titles and labels
plt.title('Plant Weight by Species')
plt.xlabel('Species')
plt.ylabel('Weight')

## Show the plot
plt.show()

## ----------- ##
## Question 2c ##
## ----------- ##

## Initially, the graph seems to show 100% of trt1 weights below the trt2 minimum.
## However, two outliers have extremely high values.

## If I understand the Python data variable, there are 3 groups of 10 values.
## [Based on the fact that there are 30 individual values, and the following code at the end of the variable:
## "group": ["ctrl"] * 10 + ["trt1"] * 10 + ["trt2"] * 10]

## So it would seem 80% of the trt1 weights are below the minimum trt2 weight.

## ----------- ##
## Question 2d ##
## ----------- ##

## Confirming the prior assumption with pandas
pandas_df = pd.DataFrame(data)

## Extracting the weight values from both groups
trt1_weights = pandas_df[pandas_df['group'] == 'trt1']['weight']
trt2_weights = pandas_df[pandas_df['group'] == 'trt2']['weight']

## Storing the minimum weight in trt2
trt2_min = trt2_weights.min()

## Calculating exaxctly how many trt1 weights are less than the trt2 minimum
trt1_weights_below_trt2 = (trt1_weights < trt2_min).sum()

## Calculating the percentage
## Note: The length of trt1 weights should be 10, but using len seems like best practice
percentage = (trt1_weights_below_trt2/ len(trt1_weights)) * 100

## Show the result
print(f"Percentage of trt1 weights below {trt2_min}: {percentage}%")
## Percentage of trt1 weights below 4.92: 80.0%

## So the exact percentage of the "trt1" weights that are below the minimum "trt2" weight is indeed 80%.

## ----------- ##
## Question 2e ##
## ----------- ##

## Storing the values above 5.5
weights_above_5_5 = PlantGrowth[PlantGrowth['weight'] > 5.5]

## I initially wanted to use Purdue colors, but black, white, and gold, made for a poor-looking graph.
## So instead, here's vaporwave:
vaporwave = ["#ff71ce", "#01cdfe", "#b967ff"]

## Creating the barplot with seaborn
sns.countplot(data=weights_above_5_5, x='group', palette=vaporwave)

## Add titles and labels
plt.title('Plants per Group (weight > 5.5)')
plt.xlabel('Group')
plt.ylabel('Quantity')
plt.show()