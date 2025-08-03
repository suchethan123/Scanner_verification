import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
from PIL import Image
import pandas as pd
import random
from scipy.stats import pearsonr, skew, kurtosis
from scipy.stats import norm
from scipy.signal import wiener
from scipy.ndimage import median_filter
from itertools import combinations
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import confusion_matrix, classification_report,ConfusionMatrixDisplay
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.impute import SimpleImputer
from skimage.color import rgb2gray
from skimage.filters import sobel
from skimage.restoration import estimate_sigma
import pandas as pd
from libsvm.svmutil import *  
from time import time

def read_image(path):
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Image not found: {path}")
    return img.astype(np.float32)

def slice_image(img, block_size=(512, 384)):
    h, w, _ = img.shape
    blocks = []
    col_indices = []
    for i in range(0, h, block_size[1]):
        for j in range(0, w, block_size[0]):
            if i + block_size[1] <= h and j + block_size[0] <= w:
                    block = img[i:i + block_size[1], j:j + block_size[0]]
                    blocks.append(block)
                    col = j// block_size[0]
                    col_indices.append(col)
    return blocks, col_indices


def denoise_filters(image):
    filter_bank = []
    for i in range(3): 
        channel = image[:, :, i]
        f1 = cv2.GaussianBlur(channel, (5, 5), 1)  
        f2 = median_filter(channel, size=3)
        f3 = wiener(channel, (3, 3))
        f4 = wiener(channel, (5, 5))
        filter_bank.append([f1, f2, f3, f4])
    return filter_bank



def extract_noise(image, filtered):
    return image - filtered

def average_row_col(noise):
    return np.mean(noise, axis=0), np.mean(noise, axis=1)

def correlation_with_mean(noise, mean_row, mean_col):
    h, w = noise.shape
    row_corrs = [pearsonr(noise[i, :], mean_row)[0] for i in range(h)]
    col_corrs = [pearsonr(noise[:, j], mean_col)[0] for j in range(w)]
    return np.array(row_corrs), np.array(col_corrs)

def periodicity_diff(row_corrs, col_corrs):
    num = np.sum(row_corrs**2) - np.sum(col_corrs**2)
    denom = np.sum(col_corrs**2) + 1e-8
    return (num / denom) * 100


def compute_features(noise):
    mean_row, mean_col = average_row_col(noise)
    row_corrs, col_corrs = correlation_with_mean(noise, mean_row, mean_col)

    feat1 = [np.mean(row_corrs), np.std(row_corrs), skew(row_corrs), kurtosis(row_corrs)]
    feat2 = [np.mean(col_corrs), np.std(col_corrs), skew(col_corrs), kurtosis(col_corrs)]
    feat3 = [np.std(mean_row), skew(mean_row), kurtosis(mean_row)]
    feat4 = [np.std(mean_col), skew(mean_col), kurtosis(mean_col)]
    diff = periodicity_diff(row_corrs, col_corrs)

    return feat1 + feat2 + feat3 + feat4 + [diff], mean_row, mean_col

def extract_204D_feature(image):
    features = []
    row_means_by_filter = [[] for _ in range(4)]
    col_means_by_filter = [[] for _ in range(4)]
    filter_outputs = denoise_filters(image)

    for c in range(3): 
        for f_idx, denoised in enumerate(filter_outputs[c]):
            noise = extract_noise(image[:, :, c], denoised)
            feat, mean_row, mean_col = compute_features(noise)
            features.extend(feat)
            row_means_by_filter[f_idx].append(mean_row)
            col_means_by_filter[f_idx].append(mean_col)

    for f_idx in range(4): 
        for ch1, ch2 in combinations(range(3), 2):
            r_corr = pearsonr(row_means_by_filter[f_idx][ch1], row_means_by_filter[f_idx][ch2])[0]
            c_corr = pearsonr(col_means_by_filter[f_idx][ch1], col_means_by_filter[f_idx][ch2])[0]
            features.extend([r_corr, c_corr])
    return np.nan_to_num(np.array(features))

def process_dataset(base_folder):
    all_features = []
    labels = []
    filenames = []
    label_map = {}

    for idx, folder in enumerate(sorted(os.listdir(base_folder))):
        scanner_path = os.path.join(base_folder, folder)
        if not os.path.isdir(scanner_path):
            continue

        label_map[idx] = folder
        print(f"\nProcessing scanner folder: {folder} as label {idx}")

        image_count = 0
        image_files = sorted([
            f for f in os.listdir(scanner_path)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.tiff'))
        ])
        total_images = min(len(image_files), 10)
        start_time = time()

        for file in image_files:
            if image_count >= 10:
                break

            full_path = os.path.join(scanner_path, file)
            img = read_image(full_path)
            blocks, col_indices = slice_image(img)

            for b_idx, (block, col) in enumerate(zip(blocks, col_indices)):
                column = f"col{col}"  

                features = extract_204D_feature(block)
                all_features.append(features)
                labels.append(idx)
                filenames.append(f"{folder}/{file}_block{b_idx + 1}_{column}.jpg")

            image_count += 1
            percent_complete = (image_count / total_images) * 100
            print(f"\r   → Processed {image_count}/{total_images} images ({percent_complete:.0f}%)", end='')

        print(f"\n Finished processing {folder} in {time() - start_time:.2f} seconds.")

    all_features = np.array(all_features)
    labels = np.array(labels)
    filenames = np.array(filenames)

    np.save("features/scanner_features(scan).npy", all_features)
    np.save("features/scanner_labels(scan).npy", labels)
    np.save("features/scanner_filenames(scan).npy", filenames)

    df_raw = pd.DataFrame(all_features)
    df_raw['label'] = labels
    df_raw['filename'] = filenames
    df_raw.to_csv("features/scanner_features_raw(scan).csv", index=False)

    scaler = MinMaxScaler(feature_range=(-1, 1))
    scaled_features = scaler.fit_transform(all_features)
    np.save("features/scanner_features_scaled(scan).npy", scaled_features)

    df_scaled = pd.DataFrame(scaled_features)
    df_scaled['label'] = labels
    df_scaled['filename'] = filenames
    df_scaled.to_csv("features/scanner_features_scaled(scan).csv", index=False)

    print("\n Raw and scaled features saved.")

    return label_map, scaler


if __name__ == "__main__":
    base_folder = "/home/haricharan/Desktop/DIP project/scanner dataset"
    label_map, scaler = process_dataset(base_folder)
    print("\n Label Mapping:", label_map)