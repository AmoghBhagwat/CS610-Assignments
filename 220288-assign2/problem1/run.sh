for i in 1 2 4 8 16 32 64 128
do
    for j in 1 2 4 8 16 32 64 128 256 512
    do
        for k in 1 2 4 8 16 32 64 128 256 512
        do
            echo "(i,j,k)=($i,$j,$k)" >> problem1_results.txt
            ./problem1.out $i $j $k >> problem1_results.txt
        done
    done
done
