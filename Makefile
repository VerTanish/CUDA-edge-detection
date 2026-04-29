all:
	nvcc main.cu -o app -std=c++17

run:
	./app images/input images/output

clean:
	rm -f app