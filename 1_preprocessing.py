# -*- coding: utf-8 -*-
# JD Air Conditioner Data Preprocessing | Implemented: 1.Text Cleaning 2.Target Field Filtering 3.Time Format Standardization | Removed: Low Rating Filtering
import pandas as pd
import re
from datetime import datetime
import emoji  # Need to install in advance: pip install emoji

# ===================== Fixed Configuration =====================
EXCEL_PATH = r"D:\Paper\xingweiXulieHeWenben\0_JD_airConditioner.xlsx"  # Absolute path of data source
SAVE_PATH = r"D:\Paper\xingweiXulieHeWenben\0_JD_airConditioner_processed.xlsx"  # Save path after processing

# [Configurable] Target field list (modify the fields to retain according to paper requirements)
TARGET_FIELDS = ["rating", "review_content", "review_time", "user_id", "product_id"]  # Example fields, adjust as needed


# ===================== Core Preprocessing Functions =====================
def preprocess_rating(rating_series):
    """Keep the original logic: Standardize the rating column format (1 star/star5 etc. → pure numeric values 1-5)"""
    return rating_series.astype(str).apply(lambda x: int(re.findall(r'[1-5]', x)[0]))


def clean_review_content(content_series):
    """
    review_content text cleaning (core of "Basic Data - Text Cleaning" in the paper)
    Cleaning logic:
    1. Remove emoji expressions
    2. Remove HTML tags and special symbols (¥#@&* etc.)
    3. Remove extra spaces/line breaks
    4. Retain Chinese characters, numbers, and common punctuation marks (。，！？；：""''())
    """

    def clean_single_content(content):
        if pd.isna(content):
            return ""  # Handle null values as empty strings
        # Convert to string and remove emojis
        content = str(content)
        content = emoji.replace_emoji(content, replace='')
        # Remove HTML tags (e.g., <br/>、<p> etc.)
        content = re.sub(r'<.*?>', '', content)
        # Retain Chinese characters, numbers, common punctuation, remove other special characters
        content = re.sub(r'[^\u4e00-\u9fa50-9。，！？；：""''()（）、·]', '', content)
        # Remove extra spaces and line breaks
        content = re.sub(r'\s+', '', content)
        return content.strip()

    return content_series.apply(clean_single_content)


def standardize_review_time(time_series):
    """
    review_time format standardization (lightweight and necessary)
    Compatible formats: 2023-06-01 / 2023/06/01 / 2023年06月01日 / 2023-06-01 12:00:00
    Unified output: YYYY-MM-DD format string
    """

    def standardize_single_time(time_str):
        if pd.isna(time_str):
            return ""  # Handle null values as empty strings
        time_str = str(time_str).strip()
        # Process common time formats
        try:
            # Match formats: year-month-day / year/month/day / yearmonthday
            match = re.match(r'(\d{4})[-/年](\d{1,2})[-/月](\d{1,2})[日]?', time_str)
            if match:
                year, month, day = match.groups()
                return f"{year}-{month.zfill(2)}-{day.zfill(2)}"
            # Match format with hours, minutes and seconds (2023-06-01 12:00:00)
            dt = datetime.strptime(time_str, "%Y-%m-%d %H:%M:%S")
            return dt.strftime("%Y-%m-%d")
        except:
            return ""  # Return empty string for unparseable time

    return time_series.apply(standardize_single_time)


def filter_target_fields(df, target_fields):
    """Target field filtering: Only retain the configured fields (ensure fields exist)"""
    existing_fields = [f for f in target_fields if f in df.columns]
    missing_fields = [f for f in target_fields if f not in df.columns]
    if missing_fields:
        print(f"⚠️ Warning: The following target fields do not exist in the data source and have been skipped: {missing_fields}")
    return df[existing_fields]


def main_preprocess():
    """Main preprocessing function: Integrate all necessary logic, no low rating filtering"""
    # 1. Load original data
    df = pd.read_excel(EXCEL_PATH)
    print(f"📊 Total rows of original data: {len(df)} | Original fields: {df.columns.tolist()}")

    # 2. Core field preprocessing (in required order)
    if "rating" in df.columns:
        df['rating'] = preprocess_rating(df['rating'])
        print("✅ The rating column has been standardized to pure numeric values 1-5")

    if "review_content" in df.columns:
        df['review_content'] = clean_review_content(df['review_content'])
        print("✅ review_content text cleaning completed")

    if "review_time" in df.columns:
        df['review_time'] = standardize_review_time(df['review_time'])
        print("✅ review_time format has been standardized to YYYY-MM-DD")

    # 3. Target field filtering (core requirement)
    df = filter_target_fields(df, TARGET_FIELDS)
    print(f"✅ Target field filtering completed, retained fields: {df.columns.tolist()}")

    # 4. Return processed data (no low rating filtering)
    return df


# ===================== One-click Run + Result Verification =====================
if __name__ == "__main__":
    # Execute full preprocessing
    df_processed = main_preprocess()

    # Result verification
    print("\n📋 Preprocessing result verification:")
    if "rating" in df_processed.columns:
        print(f"   Unique values of rating column: {df_processed['rating'].unique()}")
    if "review_time" in df_processed.columns:
        print(f"   review_time examples (first 5 entries): {df_processed['review_time'].head().tolist()}")
    if "review_content" in df_processed.columns:
        print(f"   review_content cleaning example (1st entry): {df_processed['review_content'].iloc[0][:50]}...")
    print(f"   Total rows after processing: {len(df_processed)} (No low rating filtering performed, row count is the same as original)")

    # Save processed data (do not overwrite original file)
    df_processed.to_excel(SAVE_PATH, index=False)
    print(f"\n✅ Preprocessing completed! Data has been saved to: {SAVE_PATH}")