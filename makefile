PROG = run
ODIR = obj
SDIR = src
IDIR = lib/imgui

CXX = clang++
CXXFLAGS = -std=c++17 -Wall -O2 -Imetal-cpp -I$(IDIR) $(shell sdl2-config --cflags)
LDFLAGS = $(shell sdl2-config --libs) -framework Metal -framework Foundation -framework QuartzCore -framework Cocoa

IMGUI_OBJS = $(ODIR)/imgui.o $(ODIR)/imgui_draw.o $(ODIR)/imgui_tables.o \
             $(ODIR)/imgui_widgets.o $(ODIR)/imgui_impl_sdl2.o $(ODIR)/imgui_impl_metal.o

$(PROG): $(ODIR)/main.o $(ODIR)/simulation.o $(IMGUI_OBJS)
	$(CXX) -o $@ $^ $(LDFLAGS)
	codesign -s - $@

$(ODIR)/main.o: $(SDIR)/main.mm $(SDIR)/types.h $(SDIR)/simulation.h
	$(CXX) $(CXXFLAGS) -ObjC++ -c -o $@ $<

$(ODIR)/simulation.o: $(SDIR)/simulation.mm $(SDIR)/types.h $(SDIR)/simulation.h
	$(CXX) $(CXXFLAGS) -ObjC++ -c -o $@ $<

$(ODIR)/imgui.o: $(IDIR)/imgui.cpp
	$(CXX) $(CXXFLAGS) -c -o $@ $<
$(ODIR)/imgui_draw.o: $(IDIR)/imgui_draw.cpp
	$(CXX) $(CXXFLAGS) -c -o $@ $<
$(ODIR)/imgui_tables.o: $(IDIR)/imgui_tables.cpp
	$(CXX) $(CXXFLAGS) -c -o $@ $<
$(ODIR)/imgui_widgets.o: $(IDIR)/imgui_widgets.cpp
	$(CXX) $(CXXFLAGS) -c -o $@ $<
$(ODIR)/imgui_impl_sdl2.o: $(IDIR)/imgui_impl_sdl2.cpp
	$(CXX) $(CXXFLAGS) -c -o $@ $<
$(ODIR)/imgui_impl_metal.o: $(IDIR)/imgui_impl_metal.mm
	$(CXX) $(CXXFLAGS) -ObjC++ -c -o $@ $<

.PHONY: clean
clean:
	rm -f $(ODIR)/*.o $(PROG)
