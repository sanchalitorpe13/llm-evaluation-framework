import asyncio
import os
from dotenv import load_dotenv
from adapters.openai_adapter import OpenAIAdapter

load_dotenv()

async def main():
    adapter = OpenAIAdapter(model_name="gpt-4o")
    response = await adapter.generate("Say hello in one sentence.")
    print(response)

if __name__ == "__main__":
    asyncio.run(main())