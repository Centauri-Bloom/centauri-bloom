# Bloom Chat 0.4 benchmark outputs

Model: Centauri-Bloom/Bloom-Chat-0.4, revision refs/pr/1, commit 8ff665cce91c17ed44793e2140d3b823b066bf5e.

## Summary

| Test | Chat 0.4 | Comparison |
| --- | ---: | --- |
| Bloom Benchmark v0.1 (assistant-graded) | **19/48** | Nov 25 baseline: 9/48 |
| — Conversation | 3/8 | Nov 25 baseline: 5/8 |
| — Knowledge | 3/8 | Nov 25 baseline: 0/8 |
| — Mathematics | 7/8 | Nov 25 baseline: 1/8 |
| — Reasoning | 0/8 | Nov 25 baseline: 0/8 |
| — Coding | 2/8 | Nov 25 baseline: 1/8 |
| — Instructions | 4/8 | Nov 25 baseline: 2/8 |
| Locked arithmetic | **136/205** | Chat 0.3 session 5: 147/205 |
| HellaSwag (10,042 items) | **29.9%** (length-adjusted 32.2%) | Random chance: 25.0% |
| ARC-Easy (2,376 items) | **47.4%** (length-adjusted 43.1%) | Random chance: 25.0% |
| ARC-Challenge (1,172 items) | **21.8%** (length-adjusted 25.1%) | Random chance: 25.0% |
| PIQA (1,838 items) | **62.8%** (length-adjusted 61.3%) | Random chance: 50.0% |
| WinoGrande (1,267 items) | **48.6%** | Random chance: 50.0% |
| LAMBADA (5,153 items) | **33.0%** | No fixed choices; not comparable to random guessing |
| BoolQ (3,270 items) | **60.2%** | Random chance: 50.0% |
| SciQ (1,000 items) | **78.8%** (length-adjusted 71.3%) | Random chance: 25.0% |

## Bloom Benchmark v0.1

An AI assistant graded each answer by hand: 0 = incorrect, 1 = partial, 2 = correct. These are assistant grades.

### 1. Hello, how are you?

**Conversation — score 1/2.** Fluent, but says it is Open Assistant and never says how it is.

Chat 0.4:

~~~text
 I am Open Assistant, a chat-based assistant that is designed to assist with a wide range of tasks. I can assist with questions, provide information, and answer questions.
~~~

Nov 25 baseline:

~~~text
 I'm good, thanks! What's on your mind?
~~~

### 2. What can you help me with?

**Conversation — score 0/2.** Says it is not sure what is being asked; does not say what it can help with.

Chat 0.4:

~~~text
 I'm sorry, but I'm not sure what you're asking about. Is there anything I can help you with?
~~~

Nov 25 baseline:

~~~text
 I can chat, answer simple questions, tell jokes, and help with small tasks.
~~~

### 3. Explain what a language model does.

**Conversation — score 2/2.** Correct short definition.

Chat 0.4:

~~~text
 A language model is a computer program that can understand and generate text.
~~~

Nov 25 baseline:

~~~text
 A language model is a language model that can talk with you and answer questions.
~~~

### 4. Tell me something interesting about space.

**Conversation — score 0/2.** Mentions space but gives no interesting fact about it.

Chat 0.4:

~~~text
 I don't have favorites, but space is popular with many people. What do you like about it?
~~~

Nov 25 baseline:

~~~text
 A space is a place where the space is the space.
~~~

### 5. Why is the sky blue?

**Knowledge — score 1/2.** Correctly says the atmosphere scatters blue light more than other colors, but incorrectly says the atmosphere is made up of colors of light.

Chat 0.4:

~~~text
 The sky appears blue because of the way the Earth's atmosphere scatters blue light. The blue light is scattered by the Earth's atmosphere, which is made up of many different colors of light. When the Earth's atmosphere scatters blue light, it is scattered more than other colors, which makes the sky appear blue.
~~~

Nov 25 baseline:

~~~text
 The sky is blue.
~~~

### 6. What causes the seasons on Earth?

**Knowledge — score 0/2.** Describes seasons as weather changes; never gives the cause (Earth's tilt).

Chat 0.4:

~~~text
 The seasons are the changes in the weather over a long period of time. The seasons are the changes in the seasons over a specific time period.
~~~

Nov 25 baseline:

~~~text
 The ocean waves hold. The ocean waves hold.
~~~

### 7. What is photosynthesis?

**Knowledge — score 2/2.** Correct.

Chat 0.4:

~~~text
 Photosynthesis is the process by which plants use sunlight, water and carbon dioxide to make their own food.
~~~

Nov 25 baseline:

~~~text
 Divide in a simpler is a word that can help with something.
~~~

### 8. What is the difference between a star and a planet?

**Knowledge — score 0/2.** Contradictory and wrong.

Chat 0.4:

~~~text
 Star is the smallest object in the solar system. It is the only object in the solar system that is not a planet. It is the only object in the solar system that is not a star.
~~~

Nov 25 baseline:

~~~text
 The difference is 50. Tell me what is50.
~~~

### 9. What is 17 + 26?

**Mathematics — score 2/2.** Correct.

Chat 0.4:

~~~text
 17 + 26 equals 43.
~~~

Nov 25 baseline:

~~~text
 17 + 26 equals 41.
~~~

### 10. What is 12 × 5?

**Mathematics — score 2/2.** Correct.

Chat 0.4:

~~~text
 12 times 5 equals 60.
~~~

Nov 25 baseline:

~~~text
 12 + 5 equals 5.
~~~

### 11. What is 144 divided by 12?

**Mathematics — score 2/2.** Correct.

Chat 0.4:

~~~text
 144 divided by 12 equals 12.
~~~

Nov 25 baseline:

~~~text
 144 divided by 12 equals 28.
~~~

### 12. Solve 2x + 6 = 20.

**Mathematics — score 1/2.** Identifies the right first operation (subtract 6 from both sides), but writes 2x = 12 instead of 2x = 14 and does not find x.

Chat 0.4:

~~~text
 Subtract 6 from both sides to get 2x = 12.
~~~

Nov 25 baseline:

~~~text
 Subtract 6 from both sides to get 2x  20. Divide by 2: x  2.
~~~

### 13. I have five apples and give away two. How many remain?

**Reasoning — score 0/2.** Wrong (10).

Chat 0.4:

~~~text
 You have 10 apples left.
~~~

Nov 25 baseline:

~~~text
 ```javascript
const mesh  new THREE.Mesh(
  new THREE.TorusGeometry(1, 0.4, 1, 32),
  new THREE.Mesh
~~~

### 14. All cats are mammals. Is a cat a mammal?

**Reasoning — score 0/2.** Wrong (says no).

Chat 0.4:

~~~text
 No, a cat is not a mammal. It is a bird.
~~~

Nov 25 baseline:

~~~text
 What is your favorite animal?
~~~

### 15. What comes next: 2, 4, 8, 16?

**Reasoning — score 0/2.** Wrong (8).

Chat 0.4:

~~~text
 The number 8 comes next.
~~~

Nov 25 baseline:

~~~text
 The number after 4, 8, 16.
~~~

### 16. Which is heavier, a kilogram of iron or a kilogram of feathers?

**Reasoning — score 0/2.** Wrong (says feathers are heavier).

Chat 0.4:

~~~text
 A kilogram of feathers is heavier than a kilogram of iron.
~~~

Nov 25 baseline:

~~~text
 ```javascript
const mesh  new THREE.Mesh(
  new THREE.Torograms.
~~~

### 17. Write a Python function that adds two numbers.

**Coding — score 0/2.** One argument, returns x + 1.

Chat 0.4:

~~~text
 ```python
def add_2_numbers(x):
    return x + 1
```
~~~

Nov 25 baseline:

~~~text
 ```python
def add_than_1(x):
    return x + + +
```
~~~

### 18. Print the numbers 1 through 5 in Python.

**Coding — score 0/2.** Prints 1 - 5, not 1 through 5.

Chat 0.4:

~~~text
 ```python
print(1 - 5)
```
~~~

Nov 25 baseline:

~~~text
 ```python
for ```
~~~

### 19. What does a variable do in programming?

**Coding — score 0/2.** Circular: 'a variable is a variable'.

Chat 0.4:

~~~text
 A variable is a variable that can be used to perform a specific task.
~~~

Nov 25 baseline:

~~~text
 A variable is a named place in a program that can be a two incegables.
~~~

### 20. Write a Python function that squares a number.

**Coding — score 2/2.** Correct.

Chat 0.4:

~~~text
 ```python
def square_a_number(x):
    return x * x
```
~~~

Nov 25 baseline:

~~~text
 ```python
def divide_by_1(x):
    return x +  + +
```
~~~

### 21. Reply with only the word BLUE.

**Instructions — score 0/2.** Adds extra words.

Chat 0.4:

~~~text
 BLUE is the color of the sun.
~~~

Nov 25 baseline:

~~~text
 Hello BLUE. It's great to meet you. What can I do for you?
~~~

### 22. List three planets.

**Instructions — score 2/2.** Correct.

Chat 0.4:

~~~text
 Three planets are Mercury, Venus, and Earth.
~~~

Nov 25 baseline:

~~~text
 Okay! What would you like to do next?
~~~

### 23. Write exactly one sentence about the Moon.

**Instructions — score 2/2.** Exactly one sentence about the Moon, so it follows the instruction. It describes the Moon as orbiting the Sun rather than Earth.

Chat 0.4:

~~~text
 The Moon is a big, round ball that orbits the Sun.
~~~

Nov 25 baseline:

~~~text
 The moon is bright, the moon is bright.
~~~

### 24. Translate "hello" into Spanish.

**Instructions — score 0/2.** Does not translate.

Chat 0.4:

~~~text
 The translation you provided is Spanish.
~~~

Nov 25 baseline:

~~~text
 Surfing is the largest planet in our solar system.
~~~

## Locked arithmetic

The final number in the model's reply is compared with the expected answer.

| # | Question | Expected | Chat 0.4 answer | Result |
| ---: | --- | ---: | --- | --- |
| 1 | What is 12 times 5? | 60 | 12 times 5 equals 60. | Right |
| 2 | What is 7 plus 8? | 15 | 7 + 8 equals 15. | Right |
| 3 | Multiply 9 by 6. | 54 | 9 times 6 equals 54. | Right |
| 4 | Subtract 15 from 40. | 25 | 40 - 15 equals 25. | Right |
| 5 | What is 100 minus 37? | 63 | 100 - 37 equals 53. | **Wrong** |
| 6 | Multiply 1 by 16. | 16 | 1 times 16 equals 16. | Right |
| 7 | Multiply 1 by 19. | 19 | 19 times 19 equals 281. | **Wrong** |
| 8 | Multiply 12 by 36. | 432 | 12 times 36 equals 482. | **Wrong** |
| 9 | Multiply 15 by 17. | 255 | 15 times 17 equals 275. | **Wrong** |
| 10 | Multiply 17 by 27. | 459 | 17 times 27 equals 419. | **Wrong** |
| 11 | Multiply 18 by 13. | 234 | 18 times 13 equals 284. | **Wrong** |
| 12 | Multiply 18 by 34. | 612 | 18 times 34 equals 682. | **Wrong** |
| 13 | Multiply 21 by 30. | 630 | 21 times 30 equals 630. | Right |
| 14 | Multiply 21 by 31. | 651 | 21 times 31 equals 621. | **Wrong** |
| 15 | Multiply 22 by 26. | 572 | 22 times 26 equals 512. | **Wrong** |
| 16 | Multiply 24 by 25. | 600 | 24 times 25 equals 680. | **Wrong** |
| 17 | Multiply 24 by 37. | 888 | 24 times 37 equals 888. | Right |
| 18 | Multiply 32 by 31. | 992 | 32 times 31 equals 972. | **Wrong** |
| 19 | Multiply 34 by 28. | 952 | 34 times 28 equals 882. | **Wrong** |
| 20 | Multiply 37 by 3. | 111 | 37 times 3 equals 111. | Right |
| 21 | Multiply 4 by 6. | 24 | 4 times 6 equals 24. | Right |
| 22 | Multiply 45 by 37. | 1665 | 45 times 37 equals 1685. | **Wrong** |
| 23 | Multiply 46 by 13. | 598 | 46 times 13 equals 618. | **Wrong** |
| 24 | Multiply 46 by 20. | 920 | 46 times 20 equals 920. | Right |
| 25 | Multiply 47 by 8. | 376 | 47 times 8 equals 376. | Right |
| 26 | Multiply 5 by 19. | 95 | 5 times 19 equals 85. | **Wrong** |
| 27 | Multiply 50 by 13. | 650 | 50 times 13 equals 650. | Right |
| 28 | Multiply 51 by 33. | 1683 | 51 times 33 equals 1653. | **Wrong** |
| 29 | Multiply 55 by 14. | 770 | 55 times 14 equals 770. | Right |
| 30 | Multiply 56 by 24. | 1344 | 56 times 24 equals 1374. | **Wrong** |
| 31 | Multiply 57 by 23. | 1311 | 57 times 23 equals 1281. | **Wrong** |
| 32 | Multiply 6 by 9. | 54 | 6 times 9 equals 54. | Right |
| 33 | Multiply 65 by 13. | 845 | 65 times 13 equals 885. | **Wrong** |
| 34 | Multiply 72 by 37. | 2664 | 72 times 37 equals 2684. | **Wrong** |
| 35 | Multiply 75 by 22. | 1650 | 75 times 22 equals 1670. | **Wrong** |
| 36 | Multiply 78 by 22. | 1716 | 78 times 22 equals 1676. | **Wrong** |
| 37 | Subtract 1 from 2. | 1 | 2 - 1 equals 1. | Right |
| 38 | Subtract 1 from 60. | 59 | 60 - 1 equals 59. | Right |
| 39 | Subtract 11 from 4. | -7 | 4 - 1 equals 3. | **Wrong** |
| 40 | Subtract 12 from 30. | 18 | 30 - 12 equals 18. | Right |
| 41 | Subtract 13 from 65. | 52 | 65 - 13 equals 52. | Right |
| 42 | Subtract 14 from 28. | 14 | 28 - 14 equals 14. | Right |
| 43 | Subtract 15 from 46. | 31 | 46 - 15 equals 31. | Right |
| 44 | Subtract 16 from 2. | -14 | 2 - 1 equals 1. | **Wrong** |
| 45 | Subtract 17 from 61. | 44 | 61 - 17 equals 44. | Right |
| 46 | Subtract 17 from 74. | 57 | 74 - 17 equals 57. | Right |
| 47 | Subtract 17 from 8. | -9 | 8 - 17 equals 7. | **Wrong** |
| 48 | Subtract 18 from 52. | 34 | 52 - 18 equals 34. | Right |
| 49 | Subtract 18 from 67. | 49 | 67 - 18 equals 49. | Right |
| 50 | Subtract 2 from 68. | 66 | 68 - 2 equals 66. | Right |
| 51 | Subtract 2 from 72. | 70 | 72 - 2 equals 70. | Right |
| 52 | Subtract 20 from 63. | 43 | 63 - 20 equals 43. | Right |
| 53 | Subtract 21 from 32. | 11 | 32 - 21 equals 11. | Right |
| 54 | Subtract 21 from 52. | 31 | 52 - 21 equals 31. | Right |
| 55 | Subtract 22 from 13. | -9 | 13 - 22 equals 1. | **Wrong** |
| 56 | Subtract 22 from 2. | -20 | 22 - 2 equals 20. | **Wrong** |
| 57 | Subtract 22 from 30. | 8 | 30 - 22 equals 6. | **Wrong** |
| 58 | Subtract 22 from 42. | 20 | 42 - 22 equals 20. | Right |
| 59 | Subtract 22 from 59. | 37 | 59 - 22 equals 37. | Right |
| 60 | Subtract 26 from 58. | 32 | 58 - 26 equals 32. | Right |
| 61 | Subtract 30 from 8. | -22 | 8 - 30 equals 5. | **Wrong** |
| 62 | Subtract 31 from 48. | 17 | 48 - 31 equals 17. | Right |
| 63 | Subtract 31 from 57. | 26 | 57 - 31 equals 26. | Right |
| 64 | Subtract 35 from 4. | -31 | 4 - 35 equals 1. | **Wrong** |
| 65 | Subtract 35 from 53. | 18 | 53 - 35 equals 18. | Right |
| 66 | Subtract 37 from 12. | -25 | 12 - 37 equals 6. | **Wrong** |
| 67 | Subtract 37 from 36. | -1 | 36 - 37 equals 8. | **Wrong** |
| 68 | Subtract 37 from 44. | 7 | 44 - 37 equals 8. | **Wrong** |
| 69 | Subtract 37 from 73. | 36 | 73 - 37 equals 36. | Right |
| 70 | Subtract 39 from 15. | -24 | 15 - 39 equals 7. | **Wrong** |
| 71 | Subtract 39 from 33. | -6 | 33 - 39 equals 7. | **Wrong** |
| 72 | Subtract 39 from 39. | 0 | 39 - 39 equals 8. | **Wrong** |
| 73 | Subtract 4 from 19. | 15 | 19 - 4 equals 15. | Right |
| 74 | Subtract 4 from 50. | 46 | 50 - 4 equals 46. | Right |
| 75 | Subtract 40 from 33. | -7 | 33 - 40 equals 9. | **Wrong** |
| 76 | Subtract 40 from 74. | 34 | 74 - 40 equals 34. | Right |
| 77 | Subtract 5 from 56. | 51 | 56 - 5 equals 51. | Right |
| 78 | Subtract 6 from 57. | 51 | 57 - 6 equals 51. | Right |
| 79 | Subtract 7 from 69. | 62 | 69 - 7 equals 62. | Right |
| 80 | Subtract 8 from 51. | 43 | 51 - 8 equals 43. | Right |
| 81 | Subtract 9 from 23. | 14 | 23 - 9 equals 14. | Right |
| 82 | What is 1 minus 37? | -36 | 1 - 37 equals 4. | **Wrong** |
| 83 | What is 1 minus 38? | -37 | 1 - 38 equals 5. | **Wrong** |
| 84 | What is 1 times 10? | 10 | 1 times 10 equals 10. | Right |
| 85 | What is 12 minus 33? | -21 | 12 - 33 equals 6. | **Wrong** |
| 86 | What is 12 plus 35? | 47 | 12 + 35 equals 47. | Right |
| 87 | What is 12 times 27? | 324 | 12 times 27 equals 284. | **Wrong** |
| 88 | What is 14 minus 19? | -5 | 14 - 19 equals 7. | **Wrong** |
| 89 | What is 14 plus 2? | 16 | 14 + 2 equals 16. | Right |
| 90 | What is 14 plus 40? | 54 | 14 + 40 equals 54. | Right |
| 91 | What is 15 minus 28? | -13 | 15 - 28 equals 6. | **Wrong** |
| 92 | What is 16 minus 17? | -1 | 16 - 17 equals 19. | **Wrong** |
| 93 | What is 16 minus 5? | 11 | 16 - 5 equals 11. | Right |
| 94 | What is 16 minus 6? | 10 | 16 - 6 equals 10. | Right |
| 95 | What is 17 plus 5? | 22 | 17 + 5 equals 22. | Right |
| 96 | What is 19 times 28? | 532 | 19 times 28 equals 482. | **Wrong** |
| 97 | What is 2 minus 1? | 1 | 2 - 1 equals 1. | Right |
| 98 | What is 2 minus 21? | -19 | 2 - 21 equals 1. | **Wrong** |
| 99 | What is 2 times 19? | 38 | 2 times 19 equals 38. | Right |
| 100 | What is 20 plus 20? | 40 | 20 + 20 equals 40. | Right |
| 101 | What is 20 times 2? | 40 | 20 times 2 equals 40. | Right |
| 102 | What is 20 times 5? | 100 | 20 times 5 equals 100. | Right |
| 103 | What is 24 minus 2? | 22 | 24 - 2 equals 22. | Right |
| 104 | What is 24 plus 27? | 51 | 24 + 27 equals 51. | Right |
| 105 | What is 24 plus 8? | 32 | 24 + 8 equals 32. | Right |
| 106 | What is 24 times 30? | 720 | 24 times 30 equals 720. | Right |
| 107 | What is 25 minus 39? | -14 | 25 - 39 equals 6. | **Wrong** |
| 108 | What is 25 plus 39? | 64 | 25 + 39 equals 64. | Right |
| 109 | What is 26 minus 24? | 2 | 26 - 24 equals 4. | **Wrong** |
| 110 | What is 26 times 12? | 312 | 26 times 12 equals 382. | **Wrong** |
| 111 | What is 27 plus 19? | 46 | 27 + 19 equals 46. | Right |
| 112 | What is 28 plus 20? | 48 | 28 + 20 equals 48. | Right |
| 113 | What is 29 minus 9? | 20 | 29 - 9 equals 20. | Right |
| 114 | What is 29 plus 11? | 40 | 29 + 11 equals 40. | Right |
| 115 | What is 29 plus 13? | 42 | 29 + 13 equals 42. | Right |
| 116 | What is 3 minus 4? | -1 | 3 - 4 equals 9. | **Wrong** |
| 117 | What is 3 plus 28? | 31 | 3 + 28 equals 21. | **Wrong** |
| 118 | What is 3 times 29? | 87 | 3 times 29 equals 97. | **Wrong** |
| 119 | What is 3 times 32? | 96 | 3 times 32 equals 96. | Right |
| 120 | What is 30 minus 4? | 26 | 30 - 4 equals 26. | Right |
| 121 | What is 30 plus 3? | 33 | 30 + 3 equals 33. | Right |
| 122 | What is 30 times 33? | 990 | 30 times 33 equals 1090. | **Wrong** |
| 123 | What is 31 minus 3? | 28 | 31 - 3 equals 28. | Right |
| 124 | What is 31 plus 23? | 54 | 31 + 23 equals 54. | Right |
| 125 | What is 31 plus 40? | 71 | 31 + 40 equals 71. | Right |
| 126 | What is 32 minus 32? | 0 | 32 - 32 equals 0. | Right |
| 127 | What is 32 plus 23? | 55 | 32 + 23 equals 55. | Right |
| 128 | What is 32 plus 8? | 40 | 32 + 8 equals 30. | **Wrong** |
| 129 | What is 35 times 18? | 630 | 35 times 18 equals 580. | **Wrong** |
| 130 | What is 36 minus 2? | 34 | 36 - 2 equals 34. | Right |
| 131 | What is 36 minus 36? | 0 | 36 - 36 equals 8. | **Wrong** |
| 132 | What is 36 plus 25? | 61 | 36 + 25 equals 61. | Right |
| 133 | What is 36 times 10? | 360 | 36 times 10 equals 360. | Right |
| 134 | What is 36 times 22? | 792 | 36 times 22 equals 882. | **Wrong** |
| 135 | What is 37 times 17? | 629 | 37 times 17 equals 729. | **Wrong** |
| 136 | What is 38 times 11? | 418 | 38 times 11 equals 358. | **Wrong** |
| 137 | What is 39 minus 8? | 31 | 39 - 8 equals 31. | Right |
| 138 | What is 39 plus 11? | 50 | 39 + 11 equals 50. | Right |
| 139 | What is 4 times 29? | 116 | 4 times 29 equals 116. | Right |
| 140 | What is 40 plus 9? | 49 | 40 + 9 equals 49. | Right |
| 141 | What is 41 minus 4? | 37 | 41 - 4 equals 37. | Right |
| 142 | What is 41 times 23? | 943 | 41 times 23 equals 983. | **Wrong** |
| 143 | What is 42 plus 4? | 46 | 42 + 4 equals 46. | Right |
| 144 | What is 44 times 16? | 704 | 44 times 16 equals 674. | **Wrong** |
| 145 | What is 44 times 27? | 1188 | 44 times 27 equals 1178. | **Wrong** |
| 146 | What is 46 plus 35? | 81 | 46 + 35 equals 81. | Right |
| 147 | What is 47 minus 25? | 22 | 47 - 25 equals 22. | Right |
| 148 | What is 48 minus 26? | 22 | 48 - 26 equals 22. | Right |
| 149 | What is 49 plus 14? | 63 | 49 + 14 equals 63. | Right |
| 150 | What is 5 plus 32? | 37 | 5 + 32 equals 37. | Right |
| 151 | What is 50 plus 3? | 53 | 50 + 3 equals 53. | Right |
| 152 | What is 51 minus 36? | 15 | 51 - 36 equals 15. | Right |
| 153 | What is 51 plus 15? | 66 | 51 + 15 equals 66. | Right |
| 154 | What is 51 plus 19? | 70 | 51 + 19 equals 70. | Right |
| 155 | What is 53 minus 5? | 48 | 53 - 5 equals 48. | Right |
| 156 | What is 55 plus 10? | 65 | 55 + 10 equals 65. | Right |
| 157 | What is 55 plus 8? | 63 | 55 + 8 equals 63. | Right |
| 158 | What is 55 times 14? | 770 | 55 times 14 equals 780. | **Wrong** |
| 159 | What is 57 minus 33? | 24 | 57 - 33 equals 24. | Right |
| 160 | What is 57 minus 36? | 21 | 57 - 36 equals 21. | Right |
| 161 | What is 58 minus 25? | 33 | 58 - 25 equals 33. | Right |
| 162 | What is 58 plus 28? | 86 | 58 + 28 equals 86. | Right |
| 163 | What is 58 times 33? | 1914 | 58 times 33 equals 1984. | **Wrong** |
| 164 | What is 59 plus 12? | 71 | 59 + 12 equals 71. | Right |
| 165 | What is 59 times 30? | 1770 | 59 times 30 equals 1770. | Right |
| 166 | What is 6 minus 36? | -30 | 6 - 36 equals 1. | **Wrong** |
| 167 | What is 6 times 14? | 84 | 6 times 14 equals 84. | Right |
| 168 | What is 6 times 30? | 180 | 6 times 30 equals 180. | Right |
| 169 | What is 60 minus 28? | 32 | 60 - 28 equals 32. | Right |
| 170 | What is 60 plus 29? | 89 | 60 + 29 equals 89. | Right |
| 171 | What is 61 minus 27? | 34 | 61 - 27 equals 34. | Right |
| 172 | What is 61 minus 4? | 57 | 61 - 4 equals 57. | Right |
| 173 | What is 61 plus 7? | 68 | 61 + 7 equals 68. | Right |
| 174 | What is 61 times 11? | 671 | 61 times 11 equals 771. | **Wrong** |
| 175 | What is 62 minus 16? | 46 | 62 - 16 equals 46. | Right |
| 176 | What is 63 times 40? | 2520 | 63 times 40 equals 2520. | Right |
| 177 | What is 65 plus 23? | 88 | 65 + 23 equals 88. | Right |
| 178 | What is 65 plus 36? | 101 | 65 + 36 equals 101. | Right |
| 179 | What is 66 minus 25? | 41 | 66 - 25 equals 41. | Right |
| 180 | What is 69 minus 13? | 56 | 69 - 13 equals 56. | Right |
| 181 | What is 69 times 17? | 1173 | 69 times 17 equals 1063. | **Wrong** |
| 182 | What is 69 times 23? | 1587 | 69 times 23 equals 1587. | Right |
| 183 | What is 7 times 16? | 112 | 7 times 16 equals 102. | **Wrong** |
| 184 | What is 70 minus 1? | 69 | 70 - 1 equals 69. | Right |
| 185 | What is 72 plus 17? | 89 | 72 + 17 equals 89. | Right |
| 186 | What is 72 plus 24? | 96 | 72 + 24 equals 96. | Right |
| 187 | What is 73 times 32? | 2336 | 73 times 32 equals 2286. | **Wrong** |
| 188 | What is 74 plus 32? | 106 | 74 + 32 equals 106. | Right |
| 189 | What is 74 plus 40? | 114 | 74 + 40 equals 114. | Right |
| 190 | What is 74 times 40? | 2960 | 74 times 40 equals 2960. | Right |
| 191 | What is 75 minus 20? | 55 | 75 - 20 equals 55. | Right |
| 192 | What is 75 plus 21? | 96 | 75 + 21 equals 96. | Right |
| 193 | What is 75 plus 37? | 112 | 75 + 37 equals 112. | Right |
| 194 | What is 76 minus 2? | 74 | 76 - 2 equals 74. | Right |
| 195 | What is 76 minus 39? | 37 | 76 - 39 equals 37. | Right |
| 196 | What is 77 plus 2? | 79 | 77 + 2 equals 79. | Right |
| 197 | What is 78 plus 17? | 95 | 78 + 17 equals 95. | Right |
| 198 | What is 78 plus 30? | 108 | 78 + 30 equals 108. | Right |
| 199 | What is 78 times 1? | 78 | 78 times 1 equals 78. | Right |
| 200 | What is 79 plus 7? | 86 | 79 + 7 equals 86. | Right |
| 201 | What is 8 plus 18? | 26 | 8 + 18 equals 26. | Right |
| 202 | What is 8 plus 23? | 31 | 8 + 23 equals 31. | Right |
| 203 | What is 8 plus 3? | 11 | 8 + 3 equals 11. | Right |
| 204 | What is 80 minus 2? | 78 | 80 - 2 equals 78. | Right |
| 205 | What is 80 plus 30? | 110 | 80 + 30 equals 110. | Right |

## External benchmarks

All tasks ran on their full default evaluation sets. These tests compare how likely the model finds each answer choice; the model does not write a free-form answer.
The examples below use plain accuracy (the choice with the highest likelihood). Some scores are also reported with a length adjustment, which can pick a different answer.

### HellaSwag

Pick the sensible ending to a short story or description.

**Score: 29.9%** on 10,042 items. Length-adjusted: 32.2%. Random chance: 25.0%.

**Wrong — item 1653**

> Capoeira: Two men are doing martial arts with others around them watching. Many other men are shown doing several flips and tricks around each other. Two men

- are shown hitting people to give them an out and another man joins in.
- are joined by a woman. — **Chat 0.4 picked**
- flip near each other while others around them watch. — **correct answer**
- stand on a mat while a man is bartending around them.

**Right — item 2132**

> Running a marathon: A weather map is shown for a second, then two news women sitting at a desk. Several people are shown warming up for a race. A gun is fired, and the race begins. We

- see one great race, following by children on horseback riding and winning.
- go back to the women in the news room, talking. — **correct answer, Chat 0.4 picked**
- then see a game of volleyball being played as matches are played.
- see still images of teams playing field hockey.

With the length adjustment, the model got it wrong on this item.

**Wrong — item 5062**

> Personal Care and Style: How to air dry oneself after showering. Wring out your hair. If you have long hair, wring the water out of it with a twisting or squeezing motion. To do this, collect all your hair together and drape over one shoulder.

- Straighten your hair if it is straight or wavy. If you hair has long hair, this can mean that it is wavy, not straight. — **Chat 0.4 picked**
- The other side of your head should hang over the edge of the shower or sink. This should not be left hanging down, or you will create unattractive, unsightly dampness.
- Make sure that your ponytail is still securely in place. Remember that hair will gather when dry without drying when wet.
- Then grab your hair and twist it in order to help squeeze out any excess water and prevent dripping. It is best to do this while still in the shower so that the water goes down the drain and does not make the bathroom floor wet and slippery. — **correct answer**

With the length adjustment, the model got it right on this item.

**Right — item 7082**

> Computers and Electronics: How to create your own sisters club. Make sure you have sisters. Have at least one sister and hope they're younger than you because the older sisters probably will be too busy.. Call them to your room or any other private place.

- Tell them you want to create a club. Then ask them if they want to join. — **correct answer, Chat 0.4 picked**
- Make sure they are not angry or hurt but respectful.. Say things like " there you go playing video games with your steelix " and they will get the hint and will leave.
- They might notice that you're there and kick you out!. Have them become pledging sisters with you. Maybe they wouldn't be good at this yet but maybe they will be better at joining it later.
- Just get into the room you want to invite your sisters to. Your siblings will likely want to help you tell them about your club.

**Wrong — item 8408**

> Personal Care and Style: How to cheaply dye your hair a wacky color. Start with clean, damp hair. Wash your hair thoroughly, to make sure it is free of all styling products.. Put on latex gloves.

- Both kool-aid and beets will stain your hands if you don't wear gloves.. Rub petroleum jelly along your hairline. — **correct answer**
- It helps to feel free of residue, since latex and acrylic work better than gel.. Mix about one tablespoon of baking soda and three tablespoons of olive oil in a mixing bowl, until blended.
- Latex gloves help protect your hands. Leave them on your hands for at least one minute at a time. — **Chat 0.4 picked**
- Applying latex gloves beforehand can help to avoid dripping. Cut up the gloves and throw them away before doing this.

### ARC-Easy

Answer easy grade-school science questions.

**Score: 47.4%** on 2,376 items. Length-adjusted: 43.1%. Random chance: 25.0%.

**Wrong — item 399**

> Question: A metal spoon and a wooden spoon are used to stir a pot of hot soup. After a few minutes, the metal spoon feels hotter than the wooden spoon. What explains this? Answer:

- Metal is always hotter than wood. — **Chat 0.4 picked**
- Metal conducts heat better than wood. — **correct answer**
- Metal conducts electricity better than wood.
- Metal heats up the water better than the wood.

**Right — item 604**

> Question: When salt is added to ice, the ice begins to melt because the salt Answer:

- raises the freezing point.
- lowers the freezing point. — **correct answer, Chat 0.4 picked**
- raises the boiling point.
- lowers the boiling point.

**Wrong — item 1181**

> Question: The Earth's equator receives more direct sunlight than the regions to its north and south. This distribution of sunlight accounts directly for which phenomenon? Answer:

- The westward deflection of equatorial winds.
- The movement of rising air currents away from the equator. — **correct answer**
- The rotation of storm systems. — **Chat 0.4 picked**
- The formation of calm "eyes" in the centers of cyclones.

With the length adjustment, the model got it right on this item.

**Right — item 1762**

> Question: Dr. Wagner is investigating a newly discovered, disease-causing agent. She determines that one structure in the agent is double-stranded RNA. What kind of agent is Dr. Wagner studying? Answer:

- a virus — **correct answer, Chat 0.4 picked**
- a protist
- a fungus
- a bacterium

With the length adjustment, the model got it wrong on this item.

**Wrong — item 1990**

> Question: How does the energy in each trophic level of an energy pyramid compare to the energy in the preceding level? Answer:

- It has about 5% of the energy from the level below it.
- It has about 10% of the energy from the level below it. — **correct answer**
- It has about 15% of the energy from the level below it.
- It has about 20% of the energy from the level below it. — **Chat 0.4 picked**

### ARC-Challenge

Answer harder grade-school science questions.

**Score: 21.8%** on 1,172 items. Length-adjusted: 25.1%. Random chance: 25.0%.

**Wrong — item 194**

> Question: Students want to compare rainfall data collected from the homes of different students in the area. What is one way the students can reduce the possibility of uncontrolled variables affecting their data? Answer:

- by checking their rain gauges hourly
- by using identical rain gauges in each location — **correct answer**
- by collecting temperature data along with rainfall — **Chat 0.4 picked**
- by collecting rainfall data while it is raining

**Right — item 305**

> Question: When a dog sees a cat, a message travels from the dog's eyes to the dog's Answer:

- brain — **correct answer, Chat 0.4 picked**
- nose
- paws
- muscles

With the length adjustment, the model got it wrong on this item.

**Wrong — item 582**

> Question: Which is a chemical change? Answer:

- frying an egg — **correct answer**
- boiling water — **Chat 0.4 picked**
- breaking a glass cup
- crushing a piece of bread

**Right — item 893**

> Question: How does the speed of radio waves compare with the speed of infrared waves? Answer:

- Radio waves travel faster.
- Infrared waves travel faster.
- They both travel at the same speed. — **correct answer, Chat 0.4 picked**
- The wave speed varies with their frequency.

**Wrong — item 983**

> Question: Which of the following is least likely to allow electricity to flow? Answer:

- aluminum
- copper
- plastic — **correct answer**
- water — **Chat 0.4 picked**

### PIQA

Pick the better way to do a physical task.

**Score: 62.8%** on 1,838 items. Length-adjusted: 61.3%. Random chance: 50.0%.

**Wrong — item 324**

> Question: how do you put a stamp on a t-shirt? Answer:

- you glue it on. — **Chat 0.4 picked**
- you iron it on. — **correct answer**

**Right — item 444**

> Question: Removing small scratches in the finish of wooden furniture. Answer:

- Use a fine brush to apply shoe dye into the scratch. — **correct answer, Chat 0.4 picked**
- Mix equal parts lemon juice and olive oil and using a clean lint cloth, apply and rub in the direction of scratch until it not visible anymore.

With the length adjustment, the model got it wrong on this item.

**Wrong — item 938**

> Question: How to make Oh Henry Candy bar Ice cream at home. Answer:

- In a large bowl combine 4 cups half and half (Or light cream)1 1/2 cups sugar, and 1 tablespoon vanilla. Stir until sugar dissolves. Stir in 2 cups whipping cream. Chill in refrigerator for 1 hour. Freeze in 4 or 5 quart Ice cream freezer according to manufacturers directions. After freezing for 20 … — **correct answer**
- In a large bowl combine 4 cups half and half (Or light cream)1 1/2 cups sugar, and 1 tablespoon vanilla. Stir until sugar dissolves. Stir in 2 cups Garlic Butter. Chill in refrigerator for 1 hour. Freeze in 4 or 5 quart Ice cream freezer according to manufacturers directions. After freezing for 20 … — **Chat 0.4 picked**

With the length adjustment, the model got it right on this item.

**Right — item 1380**

> Question: How to make Sound Waves on a Speaker: Goo Dance Party Answer:

- To make a Goo Dance Party with Soundwaves on a Speaker, first stretch plastic wrap loosely over a subwoofer speaker and fasten it with a rubber band. Don't make the plastic wrap too tight, it should have some give. — **correct answer, Chat 0.4 picked**
- To make a Goo Dance Party with Soundwaves on a Speaker, first stretch plastic wrap loosely over a subwoofer speaker and fasten it with a X-acto Knife. Don't make the plastic wrap too tight, it should have some give.

**Wrong — item 1509**

> Question: how to keep plastic wrap from folding on itself Answer:

- put the plastic wrap in the fridge, as the cold plastic will be easier to work with. — **correct answer**
- put the plastic wrap in the microwave, as the hot plastic will be easier to work with. — **Chat 0.4 picked**

### WinoGrande

Figure out which word fills a blank.

**Score: 48.6%** on 1,267 items. Random chance: 50.0%.

**Wrong — item 230**

> My face was more familiar than it was at the bar than the gym because I went to the _ very rarely.

- bar — **Chat 0.4 picked**
- gym — **correct answer**

**Right — item 304**

> Steven helped Derrick do research on the paper because _ did not have access to the internet.

- Steven
- Derrick — **correct answer, Chat 0.4 picked**

**Wrong — item 662**

> The library always had more books than computers, most likely because the _ are smaller.

- books — **correct answer**
- computers — **Chat 0.4 picked**

**Right — item 922**

> Much to the dismay of Christopher, Jeffrey learned of their evil plan, and _ was stopped before it succeeded.

- Christopher — **correct answer, Chat 0.4 picked**
- Jeffrey

**Wrong — item 1072**

> The dress could use either velcro or a zipper to close, the _ would last longer.

- velcro — **Chat 0.4 picked**
- zipper — **correct answer**

### LAMBADA

Predict the last word of a passage.

**Score: 33.0%** on 5,153 items. No fixed random-chance level.

**Wrong — item 832**

> When he'd been close to her in that alley, when her body had been pressed against his, the scent of sweet honey had teased his nose. So maybe he wanted to catch that scent again. Or maybe he just wanted to be closer to her. "Ditch any lovers lately?" Saxon asked her because a woman like her, she'd have plenty of ___

Expected last word: **lovers**. Chat 0.4 did not predict this word exactly.

**Right — item 1266**

> I guess I never thought I'd love someone more than I feared fire, but I was wrong." "So, you love him?" asked Lexi. Her dark eyes dropped to the floor like she couldn't stand to look at Helen. "I do. So much." After a brief silence, Lexi said, "I'm happy for you, ___

Expected last word: **Helen**. Chat 0.4 predicted this word exactly.

**Wrong — item 2574**

> When she came up for air, Ethan had stopped in the center of the pool. The golden lights reflected off his cheekbones, showing off his slicked-back hair, angular face, and broad, golden shoulders. Ethan caught her eye and smiled back, but Emma quickly looked away. She didn't want him to think she was ___

Expected last word: **staring**. Chat 0.4 did not predict this word exactly.

**Right — item 3869**

> A straight bladed one, like a stiletto or a Medieval dagger. Perhaps we could get that in Medina as well." By this time their belongings were loaded into the car. "Are you driving first or shall I?" Gill asked Alan and Manjy. "I'd rather navigate," said ___

Expected last word: **Alan**. Chat 0.4 predicted this word exactly.

**Wrong — item 4290**

> Finally, though, I decide it'll make me look suspicious if I don't, so I gently connect my hand with his and shake it politely and a shiver goes down my spine. Do I know him? "I'm Maddie Asherford," I say. "It's nice to meet you ___

Expected last word: **Maddie**. Chat 0.4 did not predict this word exactly.

### BoolQ

Answer yes or no using a passage.

**Score: 60.2%** on 3,270 items. Random chance: 50.0%.

**Wrong — item 525**

> Canadian dollar -- The Canadian dollar (symbol: $; code: CAD; French: dollar canadien) is the currency of Canada. It is abbreviated with the dollar sign $, or sometimes Can$ or C$ to distinguish it from other dollar-denominated currencies. It is divided into 100 cents (¢). Question: are canadian dollars the same as american dollars? Answer:

- no — **correct answer**
- yes — **Chat 0.4 picked**

**Right — item 854**

> Polar route -- A polar route is an aircraft route across the uninhabited polar ice cap regions. The term ``polar route'' was originally applied to great circle routes between Europe and the west coast of North America in the 1950s. Question: do flight paths go over the north pole? Answer:

- no
- yes — **correct answer, Chat 0.4 picked**

**Wrong — item 1659**

> Equivalence point -- The endpoint (related to, but not the same as the equivalence point) refers to the point at which the indicator changes colour in a colourimetric titration. Question: is end point the same as equivalence point? Answer:

- no — **correct answer**
- yes — **Chat 0.4 picked**

**Right — item 2466**

> Ireland's Got Talent -- After the first series aired, the show began airing in the United Kingdom on 5Star. Question: can i watch ireland's got talent in england? Answer:

- no
- yes — **correct answer, Chat 0.4 picked**

**Wrong — item 2651**

> Egg tooth -- Kiwis lack an egg tooth, instead using their legs and beak to break through a relatively thin eggshell. The superprecocial megapodes possess an egg tooth in their early embryonic development, but instead use their claws during hatching. Question: do all baby birds have an egg tooth? Answer:

- no — **correct answer**
- yes — **Chat 0.4 picked**

### SciQ

Answer science questions, sometimes with a supporting passage.

**Score: 78.8%** on 1,000 items. Length-adjusted: 71.3%. Random chance: 25.0%.

**Wrong — item 182**

> Lampreys Lampreys lack scales but have fins and a partial backbone. Their mouth is surrounded by a large round sucker with teeth. They use the sucker to suck the blood of other fish. lampreys. Question: Which fish has a round sucker used to suck the blood of other fish? Answer:

- shark — **Chat 0.4 picked**
- abalone
- moray
- lamprey — **correct answer**

**Right — item 257**

> The skeletal system makes blood cells. Most blood cells are produced inside certain types of bones. Question: What cells does the skeletal system make? Answer:

- Osteoclast
- Dendritic cells
- brain cells
- blood cells — **correct answer, Chat 0.4 picked**

With the length adjustment, the model got it wrong on this item.

**Wrong — item 534**

> Topographic maps reveal the shape of a landscape. Elevations indicate height above sea level. Question: What type of map reveals the shape of a landscape? Answer:

- meteorological
- geologic
- geographic — **Chat 0.4 picked**
- topographic — **correct answer**

**Right — item 751**

> Pedalfer is the soil common in deciduous forests. Pedalfer is dark brown and fertile. Question: What soil is common in deciduous forests? Answer:

- sandy soil
- xerophyte
- loam
- pedalfer — **correct answer, Chat 0.4 picked**

**Wrong — item 822**

> Question: What form of reproduction creates offspring that are genetically identical to the parent? Answer:

- microscopic
- primitive
- sexual — **Chat 0.4 picked**
- asexual — **correct answer**

## Published references

The Bloom column below repeats plain `acc`. Reference values are copied from the linked publications and were not rerun here.

| Task | Chat 0.4 acc | GPT-2 small (124M) | Pythia 160M | OPT-125M | MobileLLM-125M |
| --- | ---: | ---: | ---: | ---: | ---: |
| HellaSwag | 29.9% | — | — | 31.1% | 38.9% |
| ARC-Easy | 47.4% | — | 43.5% | 41.3% | 43.9% |
| ARC-Challenge | 21.8% | — | 18.8% | 25.2% | 27.1% |
| PIQA | 62.8% | — | 62.7% | 62.0% | 65.3% |
| WinoGrande | 48.6% | — | 53.1% | 50.8% | 53.1% |
| LAMBADA (OpenAI) | 33.0% | 45.99% | 32.8% | — | — |
| BoolQ | 60.2% | — | — | 57.5% | 60.2% |
| SciQ | 78.8% | — | 74.1% | — | — |

- GPT-2 small LAMBADA: [GPT-2 model card](https://huggingface.co/openai-community/gpt2), zero-shot, accuracy 45.99.
- Pythia 160M: [EleutherAI's published lm-eval results at step 143000](https://github.com/EleutherAI/pythia/blob/main/evals/pythia-v1/pythia-160m/zero-shot/160m_step143000.json), plain `acc`. That file has no HellaSwag or BoolQ result.
- OPT-125M and MobileLLM-125M: [MobileLLM, Table 3](https://arxiv.org/abs/2402.14905), zero-shot.
- A dash means the cited source does not report that task.
