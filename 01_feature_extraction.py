import os
import pandas as pd
import numpy as np
from scipy.stats import kurtosis


DATA_DIR = r"D:\My projects\NASA data science\archive\2nd_test\2nd_test"


if not os.path.exists(DATA_DIR):
    print(f"❌ Error: Path nahi mila -> {DATA_DIR}")
    exit()


files = [f for f in os.listdir(DATA_DIR) if not f.startswith('.')]

print(f"Total files found: {len(files)}")

if len(files) == 0:
    print("❌ Warning: folder is epty check '2nd_test' have any subfolder?")
    exit()

feature_list = []

print("Extracting features... Please wait.")
for file_name in files:
    file_path = os.path.join(DATA_DIR, file_name)
    
   
    if os.path.isfile(file_path):
        try:
            df = pd.read_csv(file_path, sep='\t', header=None)
            df.columns = ['B1', 'B2', 'B3', 'B4']
            
            b1_signal = df['B1']
            
            features = {
                'timestamp': file_name,
                'mean': b1_signal.mean(),
                'std': b1_signal.std(),
                'rms': np.sqrt(np.mean(b1_signal**2)),
                'kurtosis': kurtosis(b1_signal),
                'peak': b1_signal.abs().max()
            }
            feature_list.append(features)
        except Exception as e:
            print(f"Error reading {file_name}: {e}")


if len(feature_list) == 0:
    print(" Error: file cant be read.")
else:
    df_features = pd.DataFrame(feature_list)
    
   
    df_features['timestamp'] = pd.to_datetime(df_features['timestamp'], format='%Y.%m.%d.%H.%M.%S')
    df_features = df_features.sort_values('timestamp').reset_index(drop=True)

    
    output_file = 'bearing1_features.csv'
    df_features.to_csv(output_file, index=False)
    print(f"\n✅ Done! Successfully processed {len(df_features)} rows.")
    print(f"Saved features to '{output_file}'")
    print(df_features.head())