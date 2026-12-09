CV_FILENAME = "Ali_Hassan_AI_Engineer_CV.pdf"

CV_EVALUATION_DATASET = [
    {
        "id": "CV1",
        "query": "What technical skills are mentioned in my CV?",
        "filename": CV_FILENAME,
        "relevant_chunks": [0],
        "answerable": True,
    },
    {
        "id": "CV2",
        "query": "What databases are mentioned in my CV?",
        "filename": CV_FILENAME,
        "relevant_chunks": [0],
        "answerable": True,
    },
    {
        "id": "CV3",
        "query": "What technologies did I use in my Propertify project?",
        "filename": CV_FILENAME,
        "relevant_chunks": [0],
        "answerable": True,
    },
    {
        "id": "CV4",
        "query": "Did I use MongoDB in my Propertify project?",
        "filename": CV_FILENAME,
        "relevant_chunks": [],
        "answerable": False,
    },
    {
        "id": "CV5",
        "query": "What is my CGPA?",
        "filename": CV_FILENAME,
        "relevant_chunks": [],
        "answerable": False,
    },
]
