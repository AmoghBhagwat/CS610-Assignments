import random

for i in range(1,11):
    with open("file" + str(i) + ".txt", "w") as f:
        for j in range(10000):
            for k in range(100):
                word = ''.join(random.choices('abcdefghijklmnopqrstuvwxyz', k=10))
                f.write(word + " ")
            f.write("\n")
            