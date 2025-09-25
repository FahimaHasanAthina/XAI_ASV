from gymnasium.envs.registration import register

register(
    id='ChannelCrossing',
    entry_point='custom_gym_package.envs.channel_crossing_env:ChannelCrossingEnv',
)