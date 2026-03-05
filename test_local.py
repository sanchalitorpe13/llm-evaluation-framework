import asyncio
from adapters.huggingface_adapter import HuggingFaceAdapter

async def main():
    adapter = HuggingFaceAdapter()
    response = await adapter.generate("Say hello in one sentence.")
    print("\nModel Output:")
    print(response)

if __name__ == "__main__":
    asyncio.run(main())