project('snappy', 'cpp', version: '1.2.2',
        default_options: ['cpp_std=c++20', 'warning_level=0', 'werror=false'])

cpp = meson.get_compiler('cpp')
conf = configuration_data()
foreach name, code : {
    'HAVE_ATTRIBUTE_ALWAYS_INLINE': 'inline __attribute__((always_inline)) int f() { return 1; }',
    'HAVE_BUILTIN_CTZ': 'int f(unsigned long long n) { return __builtin_ctzll(n); }',
    'HAVE_BUILTIN_EXPECT': 'int f(int x) { return __builtin_expect(x, 1); }',
    'HAVE_BUILTIN_PREFETCH': 'void f(void* p) { __builtin_prefetch(p, 0, 3); }',
  }
  conf.set10(name, cpp.compiles(code, name: name))
endforeach
foreach name, header : {
    'HAVE_SYS_MMAN_H': 'sys/mman.h',
    'HAVE_SYS_RESOURCE_H': 'sys/resource.h',
    'HAVE_SYS_TIME_H': 'sys/time.h',
    'HAVE_SYS_UIO_H': 'sys/uio.h',
    'HAVE_UNISTD_H': 'unistd.h',
  }
  conf.set10(name, cpp.has_header(header))
endforeach
conf.set10('SNAPPY_IS_BIG_ENDIAN', host_machine.endian() == 'big')
configure_file(output: 'config.h', configuration: conf)

version = meson.project_version().split('.')
configure_file(input: 'snappy-stubs-public.h.in', output: 'snappy-stubs-public.h', format: 'cmake',
               configuration: {
                 'HAVE_SYS_UIO_H_01': conf.get('HAVE_SYS_UIO_H'),
                 'PROJECT_VERSION_MAJOR': version[0],
                 'PROJECT_VERSION_MINOR': version[1],
                 'PROJECT_VERSION_PATCH': version[2],
               })

snappy = declare_dependency(
    link_with: static_library('snappy', ['snappy.cc', 'snappy-sinksource.cc', 'snappy-stubs-internal.cc'],
                              cpp_args: ['-DHAVE_CONFIG_H']),
    include_directories: include_directories('.', is_system: true))
