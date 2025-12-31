from datasets import load_dataset
import json
import pandas as pd
import huggingface_hub as hf

NUM_DATASET_ITEMS = 1000000000
hf_api = hf.HfApi()

with open('phenotype_mapping.json', 'r') as file:
    phenotype_mapping = json.load(file)
with open('disease_mapping.json', 'r') as file:
    disease_mapping = json.load(file)
data = load_dataset('chenxz/RareBench', 'RAMEDIS')
output_df = pd.DataFrame(columns=['RareDisease', 'Phenotype'])
# print(data)
# print(data['test'][0])
for i in range(min(NUM_DATASET_ITEMS, len(data['test']))):
    evaluation = data['test'][i]
    print(f"{evaluation['RareDisease'][0]}: {disease_mapping[evaluation['RareDisease'][0]]}")
    phenotypes = []
    for symptom in evaluation['Phenotype']:
        print(f"{symptom}: {phenotype_mapping[symptom]}")
        phenotypes.append(phenotype_mapping[symptom])
    output_df = pd.concat([output_df, pd.DataFrame({'RareDisease': [disease_mapping[evaluation['RareDisease'][0]]], 'Phenotype': [phenotypes]})], ignore_index=True)

output_df.to_csv('rare_bench.csv', index=False)
hf_api.create_repo(
    repo_type='dataset',
    exist_ok=True,
    private=False,
    repo_id='The-Welcomer/rare_bench_dataset'
)
hf_api.upload_file(
    path_or_fileobj='rare_bench.csv',
    path_in_repo='rare_bench.csv',
    repo_id='The-Welcomer/rare_bench_dataset',
    repo_type='dataset',
    commit_message='Add processed RareBench dataset'
)