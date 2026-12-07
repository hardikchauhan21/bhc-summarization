.PHONY: demo dashboard

demo:
	zsh -c 'python3 src/audit.py --cases data/demo_cases.json --outputs data/demo_model_outputs.json --out-dir results'

dashboard:
	zsh -c 'streamlit run app.py'
