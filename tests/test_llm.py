from models.llm import generate_response

prompt = "Explain revenue growth in two sentences."

answer = generate_response(prompt)

print(answer)