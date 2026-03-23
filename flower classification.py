# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session
import numpy as np
import pandas as pd
import os
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
import keras 
from tqdm import tqdm
from keras.callbacks import EarlyStopping,ModelCheckpoint
from sklearn.metrics import confusion_matrix , accuracy_score
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import glob 
import pandas as pan
import matplotlib.pyplot as plotter
import warnings
warnings.filterwarnings('ignore')
df_train='/kaggle/input/flower-classification/train'
pd.DataFrame(os.listdir(df_train),columns=['Files_Name'])
Files_Name
0	astilbe
1	black_eyed_susan
2	bellflower
3	classname.txt
4	common_daisy
5	coreopsis
6	dandelion
7	water_lily
8	carnation
9	calendula
10	california_poppy
11	sunflower
12	tulip
13	rose
14	iris
df_test='/kaggle/input/flower-classification/val'
pd.DataFrame(os.listdir(df_test),columns=['Files_Name'])
Files_Name
0	astilbe
1	black_eyed_susan
2	bellflower
3	classname.txt
4	common_daisy
5	coreopsis
6	dandelion
7	water_lily
8	carnation
9	calendula
10	california_poppy
11	sunflower
12	tulip
13	rose
14	iris
files = [i for i in glob.glob(df_train + "//*//*")]
np.random.shuffle(files)
labels = [os.path.dirname(i).split("/")[-1] for i in files]
data = zip(files, labels)
dataframe = pan.DataFrame(data, columns = ["Image", "Label"])
dataframe
Image	Label
0	/kaggle/input/flower-classification/train/carn...	carnation
1	/kaggle/input/flower-classification/train/bell...	bellflower
2	/kaggle/input/flower-classification/train/carn...	carnation
3	/kaggle/input/flower-classification/train/sunf...	sunflower
4	/kaggle/input/flower-classification/train/comm...	common_daisy
...	...	...
13637	/kaggle/input/flower-classification/train/dand...	dandelion
13638	/kaggle/input/flower-classification/train/comm...	common_daisy
13639	/kaggle/input/flower-classification/train/cale...	calendula
13640	/kaggle/input/flower-classification/train/tuli...	tulip
13641	/kaggle/input/flower-classification/train/asti...	astilbe
13642 rows × 2 columns

plt.figure(figsize=(23,5))
sns.countplot(x= dataframe["Label"])
<Axes: xlabel='Label', ylabel='count'>

train_data_dir =image_data
batch_size = 32
target_size = (224,224)
validation_split = 0.2
train= tf.keras.preprocessing.image_dataset_from_directory(
    train_data_dir,
    validation_split=validation_split,
    subset="training",
    seed=100,
    image_size=target_size,
    batch_size=batch_size,
)
validation= tf.keras.preprocessing.image_dataset_from_directory(
    train_data_dir,
    validation_split=validation_split,
    subset="validation",
    seed=200,
    image_size=target_size,
    batch_size=batch_size,
)
Found 13642 files belonging to 14 classes.
Using 10914 files for training.
Found 13642 files belonging to 14 classes.
Using 2728 files for validation.
cl_nm = train.class_names
cl_nm
['astilbe',
 'bellflower',
 'black_eyed_susan',
 'calendula',
 'california_poppy',
 'carnation',
 'common_daisy',
 'coreopsis',
 'dandelion',
 'iris',
 'rose',
 'sunflower',
 'tulip',
 'water_lily']
plt.figure(figsize=(15, 20))
for images, labels in train.take(1):
    for i in range(8):
        ax = plt.subplot(8, 4, i + 1)
        plt.imshow(images[i].numpy().astype("uint8"))
        plt.title(cl_nm[labels[i]])
        plt.axis("off")

base_model = tf.keras.applications.MobileNetV3Large(input_shape=(224,224,3),include_top=False,weights='imagenet')
base_model.trainable = False
keras_model=keras.models.Sequential()
keras_model.add(base_model)
keras_model.add(keras.layers.Flatten()) 
keras_model.add(keras.layers.Dropout(0.5))
keras_model.add(keras.layers.Dense(14,activation=tf.nn.softmax))
keras_model.summary()
Downloading data from https://storage.googleapis.com/tensorflow/keras-applications/mobilenet_v3/weights_mobilenet_v3_large_224_1.0_float_no_top_v2.h5
12683000/12683000 [==============================] - 1s 0us/step
Model: "sequential"
_________________________________________________________________
 Layer (type)                Output Shape              Param #   
=================================================================
 MobilenetV3large (Functiona  (None, 7, 7, 960)        2996352   
 l)                                                              
                                                                 
 flatten (Flatten)           (None, 47040)             0         
                                                                 
 dropout (Dropout)           (None, 47040)             0         
                                                                 
 dense (Dense)               (None, 14)                658574    
                                                                 
=================================================================
Total params: 3,654,926
Trainable params: 658,574
Non-trainable params: 2,996,352
_________________________________________________________________
tf.keras.utils.plot_model(keras_model, to_file='model.png', show_shapes=True, show_layer_names=True,show_dtype=True,dpi=80)

checkpoint =ModelCheckpoint("my_keras_model.h5", save_best_only=True)
early_stopping =EarlyStopping(patience=5, restore_best_weights=True)
test= tf.keras.preprocessing.image_dataset_from_directory(
    image_test_data,
    image_size=(224,224),
    validation_split=None,
)
