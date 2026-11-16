<example_input>
KEYPHRASE: prompt with no subject
FACTS (abridged): SERIES TITLE: Alteration. IMAGES: 6, portrait 1080 × 1920 px, made September–October 2026. MODEL: Z-Image Turbo, run in ComfyUI. LORAS: Melancholy 0.10–0.40 (6 of 6), Art Vision 0.05–0.10 (6 of 6), Rust Orange and Dim Blue 0.05–0.15 (6 of 6, my own LoRA), Art Vision v3 0.15–0.30 (5 of 6, my own LoRA, trained on 46 curated Art-Rium images). PROMPTS: 6 of 6 use my fixed template "Psychologically charged conceptual photograph, <subject>, in the style of contemplative absurdities and neo-ultra panavision 70, surrealism, weirdcore/oddcore, Rust orange and dim blue, VHS filter". Subject: image 1: "merging of a door and a human, a long detail shot of a wave of foaming plastic film"; images 2, 3, 4 and 5: no words, only the digit string "#28383827272837272636372"; image 6: "extremely long shot of hovering disruptively". POST-PROCESSING: automatic tone correction on 5 of 6; film grain 50 on 2 of 6; Detail Daemon 0.15–0.40 on 6 of 6. NOTABLE: 4 of the 6 prompts name no subject at all, only my fixed style template and a digit string. NOTABLE: Images 2, 3, 4 and 5 come from the exact same prompt, word for word; only the seed and the LoRA weights changed. NOTABLE: Images 2 and 3 share every setting except the seed; images 4 and 5 share every setting except the seed.
LOOK (abridged): Image 1: A barefoot person stands in front of an orange door in a grey corridor, wrapped in clear plastic film; water splashes around head and shoulders. Image 2: Two faces grow out of a grey and orange curtain, joined at the cheek. Image 3: A woman's face, eyes closed, lit blue, under an orange hood that falls to her knees; below it two thin bare legs. Image 4: A flower with large orange-brown petals on a black stem, in grit. Image 5: Split frame: above, a blue cup on a small table in a blue room with an orange floor; below, a man in an orange shirt with a bowl where the head should be. Image 6: Dozens of orange shapes like upturned umbrellas hang on strings above a beach with orange cars.
NOTES: In dieser Serie geht es um Sensibilität, Ausdruck von emotionalem Verrücken, ein subtiles Ungleichgewicht, eine Sache die bittersüß schmeckt, harmonisch anzusehen aber bitter im Aufnehmen.
MY ANSWERS TO QUESTIONS ABOUT THIS SERIES:
Q: Wie ist die Ziffernfolge in den Prompts von Bild 2 bis 5 entstanden?
A: zufällig getippt
Q: Warum hast du statt eines Motivs nur Ziffern in den Prompt gesetzt?
A: wollte sehen, was ohne Motiv kommt
Q: Wie viele Bilder hast du aus dem Prompt ohne Motiv erzeugt, und wie viele hast du behalten?
A: um die 20-30, vier behalten
Q: Woher kommt das Motiv in den Bildern, wenn der Prompt keines nennt?
A: die LoRAs greifen gut, die Prompts sind recht kurz. Der Stil der Trainings erfüllt die Emotion der Bilder
</example_input>

<example_output>
Two faces grow out of a curtain, joined at the cheek. A woman stands under an orange hood, barefoot, eyes closed. A man has a bowl for a head. Out of grit grows a flower on a black stem. Four of the six images come from one prompt with no subject.

That prompt is my fixed style template and a string of digits that means nothing. No person, no object, no place. I wanted to see what comes when I name nothing. I set style, colour and the LoRAs, and left only the subject open. Two of the LoRAs are my own: Rust Orange and Dim Blue, and Art Vision v3, which I trained on 46 images picked from my archive. I ran the prompt 20 to 30 times and kept four.

The prompt had no subject. The images have one anyway, and it comes from what I fixed. The template asks for a psychologically charged conceptual photograph in rust orange and dim blue. My prompts are short, so the LoRAs get room, and they bring the mood of the images I trained them on. Images 2 and 3 share every setting except the seed. So do 4 and 5. The seed changed the subject. Light and colour stayed.

Only the first and the last image had a subject in the prompt. One asked for a door merging with a person in a wave of foaming plastic film. The other asked for something "hovering disruptively". The model hung orange shapes like upturned umbrellas on strings above cars by the sea.

I was after a slight imbalance. The images should look calm and leave something bitter behind.
</example_output>
