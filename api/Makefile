include ../project.mk

CC      := gcc
CFLAGS  := -std=c11 -Wall -Wextra

SRC     := $(wildcard ./src/*/*.c)
T_SRC   := $(wildcard ./tests/src/*.c)

OBJ     := $(SRC:./%.c=build/lib/%.o)
T_OBJ   := $(SRC:./%.c=build/test/%.o) $(T_SRC:./%.c=build/test/%.o)
DEPS    := $(OBJ:.o=.d) $(T_OBJ:.o=.d)

LIB     := lib$(NAME).so
TESTS   := unit_tests

.PHONY: all clean fclean tests_run coverage re compile_commands

all: $(LIB)

$(LIB): $(OBJ)
	$(CC) -O3 -flto -shared $(OBJ) -lm -o $@

# A source in src/<module>/ sees src/<module>/include first, then include/.
build/lib/%.o: ./%.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -O3 -flto -fPIC -fvisibility=hidden -MMD -MP \
		-I$(<D)/include -I./include -c $< -o $@

# Tests are white-box: they see the private tensor_t definition and macros.
build/test/%.o: ./%.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -O3 -g3 --coverage -fsanitize=address,undefined \
		-MMD -MP -I$(<D)/include -I./include \
		-include src/tensor/include/main.h -c $< -o $@

$(TESTS): $(T_OBJ)
	$(CC) --coverage -fsanitize=address,undefined $(T_OBJ) \
		-lcriterion -lm -o $@

tests_run: $(TESTS)
	./$(TESTS)

coverage: tests_run
	gcovr --exclude tests/ --branches

# For the editor (VS Code, clangd): same include paths as the build.
compile_commands:
	python3 ../tools/compile_commands.py

clean:
	rm -rf build
	find . -name "*~" -type f -delete
	find . -name "*#" -type f -delete

fclean: clean
	rm -f $(LIB) $(TESTS)

re: fclean all

-include $(DEPS)
