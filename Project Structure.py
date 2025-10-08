ai-agent-challenge/
│
├── venv/                      # Virtual environment (should be .gitignored)
├── src/                       # Python source code package
│   ├── __init__.py            # Makes src a package
│   ├── agent.py               # Core AI agent orchestration code
│   ├── check_essentials.py    # Environment & dependencies checker
│   ├── generate_parser.py     # GenAI code generation logic
│   ├── utils.py               # Utility helper functions
│   └── custom_parsers/        # Custom bank parsers, e.g. icici_parser.py
│       └── __init__.py        # Make package importable
│
├── tests1/                    # Test code (unit / integration tests)
│   ├── __init__.py            # Optional, makes tests1 a package
│   └── test_agent.py          # Tests for agent functionality
│
├── data/                      # Sample PDFs, CSVs and test data files
│   └── icici/
│       ├── icici_sample.pdf
│       └── icici_expected.csv
│
├── .gitignore                 # Git ignore rules (exclude venv, pyc etc.)
├── requirements.txt           # List of Python dependencies (pandas, google-genai, etc.)
├── README.md                  # Project overview, setup, usage instructions
└── .vscode/                   # VSCode settings and launch configs
    └── launch.json            # Debugger configuration with PYTHONPATH set
