This is a LLM engine with the following characteristics.
You should produce prompts in spanish for the configs below but all the code and comments should be in english.
The documentation should be in both languages: english and spanish.
Produce and document the structure for the input and output

The output should follow the following format based in markdown:
**bold**: This should be used for words that the therapist should emphasize
__italic__: This would be whispered.


Files:

inference_engine: it implements trt-llm library and is in charge of giving an interface to the rest of the program

prompt: In charge of parsing prompts. Prompts in prompt folder are f-string where variables can be either another prompt file (prompt:file.txt), a literal value (value:5) or a variable of the context (context:key).

main.py: Gives two interfaces: CLI and ROS services

---

Configs:
    - Rephrasing: given a sentence (this would be in the context, an argument in CLI and param in ROS service) it will produce alternatives that mean the same but rephrasing it. Another argument can be a list of sentences that can't be employed to avoid repetition.
    I want to produce some genral guidelines, for starting produce a guidelines.txt in prompts that produce text for a level 2 autism children (short sentences, literal speech, etc...).

    - Evaluation: Given a question, an answer and an expected answer it will:
        1. Evaluate if the given answer contains one of the following errors:
           1. Grammatical.
           2. Concordance: Gender or number
           3. Order of the words
           4. An incomplete sentence: What is you name? Manuel -> My name is Manuel
           5. Other: specify what in plain text
           6. Factually incorrect
           7. Not specific enough: the phone is in the room -> the pone is on the table.
    - Hints: Given a question, an answer, an expected answer and an error (one of the described above, use the same datatype) it should produce a hint. A level of the hint can be provided with 1 being the less obvious and 5 giving practically the correct answer:
        1. Whispering a little hint to point out the error: __Where exactly is the phone?__
        2. The beggining of the sentence
        3. The beggining of the sentence and the first letter of the word.
        4. The beggining of the sentence and the first syllable
        5. Almost the full answer just to him to complete one syllable and repeat the whole sentence.