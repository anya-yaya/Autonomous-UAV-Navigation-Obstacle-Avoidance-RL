import pygame
import random
import numpy as np
import gymnasium as gym
from gymnasium import spaces

WIDTH = 800
HEIGHT = 600

WHITE = (255,255,255)
RED = (255,0,0)
BLUE = (0,0,255)
BLACK = (0,0,0)

class DroneEnv(gym.Env):

    def __init__(self):

        super(DroneEnv, self).__init__()

        pygame.init()

        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("UAV Obstacle Avoidance")

        self.clock = pygame.time.Clock()

        self.action_space = spaces.Discrete(3)

        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(5,),
            dtype=np.float32
        )

        self.reset()

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        self.drone_x = 100
        self.drone_y = HEIGHT // 2

        self.drone_speed = 8

        self.obstacles = []

        self.spawn_timer = 0

        self.score = 0

        self.done = False

        obs = self.get_observation()

        return obs, {}

    def spawn_obstacle(self):

        height = random.randint(100, 300)

        gap_y = random.randint(150, HEIGHT - 150)

        top_rect = pygame.Rect(
            WIDTH,
            0,
            60,
            gap_y - 120
        )

        bottom_rect = pygame.Rect(
            WIDTH,
            gap_y + 120,
            60,
            HEIGHT
        )

        self.obstacles.append((top_rect, bottom_rect))

    def move_obstacles(self):

        new_obs = []

        for top, bottom in self.obstacles:

            top.x -= 4
            bottom.x -= 4

            if top.x > -60:
                new_obs.append((top, bottom))

        self.obstacles = new_obs

    def check_collision(self):

        drone_rect = pygame.Rect(
            self.drone_x,
            self.drone_y,
            40,
            40
        )

        for top, bottom in self.obstacles:

            if drone_rect.colliderect(top):
                return True

            if drone_rect.colliderect(bottom):
                return True

        if self.drone_y <= 0 or self.drone_y >= HEIGHT:
            return True

        return False

    def get_observation(self):

        nearest_dx = WIDTH
        nearest_dy = 0

        for top, bottom in self.obstacles:

            if top.x + 60 > self.drone_x:

                dx = top.x - self.drone_x

                if dx < nearest_dx:

                    nearest_dx = dx

                    gap_center = (
                        top.height + bottom.y
                    ) / 2

                    nearest_dy = (
                        gap_center - self.drone_y
                    )

        obs = np.array([

            self.drone_y / HEIGHT,

            nearest_dx / WIDTH,

            nearest_dy / HEIGHT,

            self.drone_speed / 10,

            len(self.obstacles) / 10

        ], dtype=np.float32)

        return obs

    def step(self, action):

        reward = 0

        if action == 0:
            self.drone_y -= self.drone_speed

        elif action == 1:
            self.drone_y += self.drone_speed

        elif action == 2:
            pass

        self.spawn_timer += 1

        if self.spawn_timer > 40:

            self.spawn_obstacle()

            self.spawn_timer = 0

        self.move_obstacles()

        collision = self.check_collision()

        if collision:

            reward = -100
            self.done = True

        else:

            reward = 2

            self.score += 1

            center_distance = abs(
                self.drone_y - HEIGHT//2
            )

            reward -= center_distance * 0.002

        obs = self.get_observation()

        self.render()

        return obs, reward, self.done, False, {}

    def render(self):

        self.screen.fill(WHITE)

        pygame.draw.rect(
            self.screen,
            BLUE,
            (
                self.drone_x,
                self.drone_y,
                40,
                40
            )
        )

        for top, bottom in self.obstacles:

            pygame.draw.rect(self.screen, BLACK, top)
            pygame.draw.rect(self.screen, BLACK, bottom)

        font = pygame.font.SysFont(None, 36)

        score_text = font.render(
            f"Score: {self.score}",
            True,
            RED
        )

        self.screen.blit(score_text, (10,10))

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()

        pygame.display.flip()

        self.clock.tick(60)

    def close(self):

        pygame.quit()