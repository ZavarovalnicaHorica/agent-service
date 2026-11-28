"""Manual live provider smoke test; not executed by pytest on import."""
from llm import invoke_with_retry, get_provider
from pydantic import BaseModel

class Reply(BaseModel):
    answer: str

if __name__=='__main__':
    print('Provider:',get_provider())
    result=invoke_with_retry([{'role':'system','content':'Return JSON with an answer field.'},
        {'role':'user','content':'What is car insurance? Answer briefly.'}],Reply)
    print(result.model_dump_json(indent=2))
