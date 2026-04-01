import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

def gender_identifier(val):
    val = str(val).lower().strip()
    
    if 'male' in val or 'man' in val or val == 'm' or val == 'msle' or val == 'mail':
        if 'female' in val or 'woman' in val:
            return 'Female'
        return 'Male'
    
    if 'female' in val or 'woman' in val or val == 'f' or 'femake' in val:
        return 'Female'
    
    return 'Other'


def clean_survey_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    # Drop unused columns
    df = df.drop(columns=['Timestamp', 'comments'], errors='ignore')

    # Filter Age
    df = df[(df['Age'] < 100) & (df['Age'] > 18)]

    # Clean Gender
    df['Gender'] = df['Gender'].apply(gender_identifier)

    # Handle Country (rare → Other)
    country_counts = df['Country'].value_counts()
    rare_countries = country_counts[country_counts < 15].index
    df['Country'] = df['Country'].replace(rare_countries, 'Other')

    # Handle State
    df.loc[df['Country'] != 'United States', 'state'] = np.nan

    state_counts = df['state'].value_counts()
    rare_states = state_counts[state_counts < 15].index
    df['state'] = df['state'].replace(rare_states, 'Other_states')
    df['state'] = df['state'].fillna('International')

    # work_interfere
    df['work_interfere'] = df['work_interfere'].fillna('Unknown')

    # self_employed (fill with mode)
    mode_val = df['self_employed'].mode()[0]
    df['self_employed'] = df['self_employed'].fillna(mode_val)

    return df

def encoding_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    # List of columns that are strictly Yes/No
    binary_cols = ['family_history', 'treatment', 'remote_work', 'tech_company', 'obs_consequence', 'self_employed']

    for col in binary_cols:
        df[col] = df[col].map({'Yes': 1, 'No': 0})

    # Mapping Work Interference
    df['work_interfere'] = df['work_interfere'].map({
        'Often': 4, 'Sometimes': 3, 'Rarely': 2, 'Never': 1, 'Unknown': 0
    })

    # Mapping Company Size (From smallest to largest)
    df['no_employees'] = df['no_employees'].map({
        '1-5': 0, '6-25': 1, '26-100': 2, '100-500': 3, '500-1000': 4, 'More than 1000': 5
    })

    # Mapping Ease of Leave
    df['leave'] = df['leave'].map({
        'Very easy': 4, 'Somewhat easy': 3, "Don't know": 2, 'Somewhat difficult': 1, 'Very difficult': 0
    })

    # The standard map for 3-choice questions
    three_point_map = {
        'Yes': 2,
        'Maybe': 1,
        'Some of them': 1,
        'Not sure': 1,
        "Don't know": 1,
        'No': 0
    }

    # List of all columns that follow this pattern
    likert_cols = [
        'benefits', 'care_options', 'wellness_program', 'seek_help', 'anonymity',
        'mental_health_consequence', 'phys_health_consequence', 'coworkers', 
        'supervisor', 'mental_health_interview', 'phys_health_interview', 'mental_vs_physical'
    ]

    for col in likert_cols:
        df[col] = df[col].map(three_point_map)


    le = LabelEncoder()
    nominal_cols = ['Gender', 'Country', 'state']

    for col in nominal_cols:
        df[col] = le.fit_transform(df[col])
    
    return df