@echo off
python run_final_project.py
python -m pip install -r requirements.txt
python -m jupyter nbconvert --to notebook --execute StudentID_Final_Project.ipynb --ExecutePreprocessor.timeout=-1
python generate_final_report.py
