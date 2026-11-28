# warm up exercises and basics for this project
import matplotlib.pyplot as plt
import numpy as np

# gravitational constant
G = 9.81

# practicing functions
def fall_distance(t, g=G):
    # calculating free-fall distance (m) after t seconds.
    return 0.5 * g * t**2

# practicing the math
t_single = 2.0
distance_single = fall_distance(t_single)
print(f"Fall distance at t = {t_single} s: {distance_single:.2f} m\n")

# practicing loops
print("For loop (t = 0.0 to 3.0 s):")
for step in range(7): 
    t = step * 0.5
    print(f"  t = {t:.1f} s -> distance = {fall_distance(t):.2f} m")

# resetting t to 0.0 before starting the while loop
t = 0.0
distance = 0.0
while distance <= 100.0:
    t += 0.1
    distance = fall_distance(t)

print(f"\nWhile loop stopped at t = {t:.2f} s (distance = {distance:.2f} m)\n")


# practicing lists
times = []
distances = []

for step in range(31):
    t = step * 0.1
    times.append(t)
    distances.append(fall_distance(t))

print("First 5 times:", [round(val, 2) for val in times[:5]])
print("First 5 distances:", [round(val, 2) for val in distances[:5]])


# practicing plotting with the lists
plt.figure()
plt.plot(times, distances)
plt.xlabel("Time (s)")
plt.ylabel("Distance (m)")
plt.title("Free Fall Distance vs. Time (Lists & Loop)")
plt.grid(True)
plt.show()


# vectorizing and then plotting
t_array = np.linspace(0, 3, 100)  
d_array = fall_distance(t_array)  

plt.figure()
plt.plot(t_array, d_array)
plt.xlabel("Time (s)")
plt.ylabel("Distance (m)")
plt.title("Free Fall Distance vs. Time (NumPy Vectorized)")
plt.grid(True)
plt.show()