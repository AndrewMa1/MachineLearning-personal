import pandas as pd
from pathlib import Path
train = pd.read_csv('processed/train_processed.csv')
print(train.head(3)[['id','cuisine','fold','num_ingredients','text']])
print('\n折叠分布:', train['fold'].value_counts().to_dict())
print('\n平均食材数:', train['num_ingredients'].mean())
test = pd.read_csv('processed/test_processed.csv')
print('\n测试集样本数:', len(test))