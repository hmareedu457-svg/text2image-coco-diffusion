# Generated image gallery

Selected from the Milestone 3 evaluation (200 COCO test captions, DPM-Solver++, 30 steps, fixed seeds). Selection rule: rank the 200 prompts by mean CLIPScore (B/32) over the three main configurations, then show 3 typical (around the median), the 2 highest and the 3 lowest. Low scores are not always failures: many COCO captions describe context a picture cannot show. The guidance panel shows two of these prompts at guidance 3, 7.5 and 12.

Files: `gallery_main_1.jpg`, `gallery_main_2.jpg`, `gallery_guidance.jpg`, `gallery_index.csv` (prompt, model, guidance, score for every image) and `images/`.

| file                                          | group         | model             |   guidance |   score_b32 | prompt                                                                      |
|:----------------------------------------------|:--------------|:------------------|-----------:|------------:|:----------------------------------------------------------------------------|
| images/main_01_SD1.5_516318.png               | typical       | SD 1.5            |        7.5 |       31.42 | A man surfing beside a bird on a cloudy day                                 |
| images/main_01_SD1.5CLIP-skip_516318.png      | typical       | SD 1.5, CLIP-skip |        7.5 |       28.98 | A man surfing beside a bird on a cloudy day                                 |
| images/main_01_SD2.1-base_516318.png          | typical       | SD 2.1-base       |        7.5 |       33.12 | A man surfing beside a bird on a cloudy day                                 |
| images/main_02_SD1.5_449579.png               | typical       | SD 1.5            |        7.5 |       31.26 | A women who is about to swing at the ball while playing tennis              |
| images/main_02_SD1.5CLIP-skip_449579.png      | typical       | SD 1.5, CLIP-skip |        7.5 |       30.3  | A women who is about to swing at the ball while playing tennis              |
| images/main_02_SD2.1-base_449579.png          | typical       | SD 2.1-base       |        7.5 |       31.96 | A women who is about to swing at the ball while playing tennis              |
| images/main_03_SD1.5_579902.png               | typical       | SD 1.5            |        7.5 |       31.25 | A motorcyclist is driving down the road next to the road barrier            |
| images/main_03_SD1.5CLIP-skip_579902.png      | typical       | SD 1.5, CLIP-skip |        7.5 |       30.99 | A motorcyclist is driving down the road next to the road barrier            |
| images/main_03_SD2.1-base_579902.png          | typical       | SD 2.1-base       |        7.5 |       31.34 | A motorcyclist is driving down the road next to the road barrier            |
| images/main_04_SD1.5_267933.png               | highest score | SD 1.5            |        7.5 |       36.55 | a painting of a row of white horses walking in a line along a stream        |
| images/main_04_SD1.5CLIP-skip_267933.png      | highest score | SD 1.5, CLIP-skip |        7.5 |       36.56 | a painting of a row of white horses walking in a line along a stream        |
| images/main_04_SD2.1-base_267933.png          | highest score | SD 2.1-base       |        7.5 |       38.39 | a painting of a row of white horses walking in a line along a stream        |
| images/main_05_SD1.5_6954.png                 | highest score | SD 1.5            |        7.5 |       37.9  | A group of children sitting in the grass with two of them holding a Frisbee |
| images/main_05_SD1.5CLIP-skip_6954.png        | highest score | SD 1.5, CLIP-skip |        7.5 |       37.95 | A group of children sitting in the grass with two of them holding a Frisbee |
| images/main_05_SD2.1-base_6954.png            | highest score | SD 2.1-base       |        7.5 |       34.93 | A group of children sitting in the grass with two of them holding a Frisbee |
| images/main_06_SD1.5_133000.png               | lowest score  | SD 1.5            |        7.5 |       24.76 | There is a train that is coming towards us on the rail                      |
| images/main_06_SD1.5CLIP-skip_133000.png      | lowest score  | SD 1.5, CLIP-skip |        7.5 |       23.21 | There is a train that is coming towards us on the rail                      |
| images/main_06_SD2.1-base_133000.png          | lowest score  | SD 2.1-base       |        7.5 |       26.22 | There is a train that is coming towards us on the rail                      |
| images/main_07_SD1.5_311180.png               | lowest score  | SD 1.5            |        7.5 |       26.33 | Someone holding out their hand with a pair of scissors on it                |
| images/main_07_SD1.5CLIP-skip_311180.png      | lowest score  | SD 1.5, CLIP-skip |        7.5 |       26.2  | Someone holding out their hand with a pair of scissors on it                |
| images/main_07_SD2.1-base_311180.png          | lowest score  | SD 2.1-base       |        7.5 |       24.62 | Someone holding out their hand with a pair of scissors on it                |
| images/main_08_SD1.5_311394.png               | lowest score  | SD 1.5            |        7.5 |       26.08 | A infant holding a baby toothbrush in his hand looking at it                |
| images/main_08_SD1.5CLIP-skip_311394.png      | lowest score  | SD 1.5, CLIP-skip |        7.5 |       25.55 | A infant holding a baby toothbrush in his hand looking at it                |
| images/main_08_SD2.1-base_311394.png          | lowest score  | SD 2.1-base       |        7.5 |       26.91 | A infant holding a baby toothbrush in his hand looking at it                |
| images/guidance_1_SD1.5_g3.0_516318.png       | guidance      | SD 1.5            |        3   |       30.22 | A man surfing beside a bird on a cloudy day                                 |
| images/guidance_1_SD1.5_g7.5_516318.png       | guidance      | SD 1.5            |        7.5 |       31.42 | A man surfing beside a bird on a cloudy day                                 |
| images/guidance_1_SD1.5_g12.0_516318.png      | guidance      | SD 1.5            |       12   |       31.27 | A man surfing beside a bird on a cloudy day                                 |
| images/guidance_1_SD2.1-base_g3.0_516318.png  | guidance      | SD 2.1-base       |        3   |       30.42 | A man surfing beside a bird on a cloudy day                                 |
| images/guidance_1_SD2.1-base_g7.5_516318.png  | guidance      | SD 2.1-base       |        7.5 |       33.12 | A man surfing beside a bird on a cloudy day                                 |
| images/guidance_1_SD2.1-base_g12.0_516318.png | guidance      | SD 2.1-base       |       12   |       29.53 | A man surfing beside a bird on a cloudy day                                 |
| images/guidance_2_SD1.5_g3.0_449579.png       | guidance      | SD 1.5            |        3   |       32.09 | A women who is about to swing at the ball while playing tennis              |
| images/guidance_2_SD1.5_g7.5_449579.png       | guidance      | SD 1.5            |        7.5 |       31.26 | A women who is about to swing at the ball while playing tennis              |
| images/guidance_2_SD1.5_g12.0_449579.png      | guidance      | SD 1.5            |       12   |       31.39 | A women who is about to swing at the ball while playing tennis              |
| images/guidance_2_SD2.1-base_g3.0_449579.png  | guidance      | SD 2.1-base       |        3   |       31.78 | A women who is about to swing at the ball while playing tennis              |
| images/guidance_2_SD2.1-base_g7.5_449579.png  | guidance      | SD 2.1-base       |        7.5 |       31.96 | A women who is about to swing at the ball while playing tennis              |
| images/guidance_2_SD2.1-base_g12.0_449579.png | guidance      | SD 2.1-base       |       12   |       31.99 | A women who is about to swing at the ball while playing tennis              |